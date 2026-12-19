"""3-Layer Memory Engine: Exact Pinned + Hybrid FTS5/Numpy Cosine + Bi-Temporal & Profiles.

- Layer 1: Exact ``pinned_facts`` table + deterministic alias lookup (never drowned by vectors).
- Layer 2: Hybrid SQLite FTS5 + in-memory numpy float32 cosine similarity (<5ms on 1k-50k rows,
  zero C++ FAISS Unicode-path crashes), optionally backed by an OpenAI-compatible batched
  embedding provider (and gracefully falling back to FTS5-only when embeddings are disabled).
- Layer 3: Bi-temporal ``memory_entries`` (``valid_from``, ``valid_to``, ``authority``) and
  non-blocking ``person_profiles`` reader capped at 1.5s with stale-while-revalidate queue.
- C4 Host-enforced Owner ACL on ``upsert_owner_pinned()`` verified strictly from ``ToolContext``
  with durable SQLite readback confirmation.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import threading
import time
import uuid
from typing import Any, Protocol, Sequence

import numpy as np

from fish_harness.types import (
    InboundEvent,
    PersonProfileSummary,
    PinnedFact,
    SessionKey,
    ToolContext,
)

from .db import HarnessDB, tokenize_for_fts


VALID_AUTHORITIES = frozenset(
    {"owner_pinned", "direct_user", "unverified_chatter", "summary_derived"}
)
AUTHORITY_WEIGHT = {
    "owner_pinned": 1.45,
    "direct_user": 1.15,
    "summary_derived": 1.0,
    "unverified_chatter": 0.75,
}
_FTS_STRIP_RE = re.compile(r"[^\w\u3400-\u9fff]+")


class EmbeddingClientProtocol(Protocol):
    async def embed_texts(self, texts: Sequence[str], *, lane: Any = "background") -> list[list[float]]: ...
    async def embed_one(self, text: str, *, lane: Any = "foreground") -> list[float]: ...


def _canon_session_str(session_key: SessionKey | str | None) -> str:
    if session_key is None:
        return ""
    if isinstance(session_key, SessionKey):
        return session_key.canonical
    raw = str(session_key).strip()
    if not raw:
        return ""
    try:
        return SessionKey.parse(raw).canonical
    except ValueError:
        return raw


def _legacy_group_id(sk: str | None) -> str | None:
    """MaiBot stored numeric group IDs, never use a raw ID for a private chat."""
    if sk and sk.startswith("group:"):
        gid = sk.removeprefix("group:")
        if gid.isascii() and gid.isdecimal():
            return gid
    return None


def _build_fts_query(query: str) -> str:
    tokenized = tokenize_for_fts(query)
    raw_terms = [t for t in tokenized.split() if t]
    if not raw_terms:
        cleaned = _FTS_STRIP_RE.sub(" ", query).strip()
        raw_terms = [t for t in cleaned.split() if t]
    if not raw_terms:
        return ""
    informative = [t for t in raw_terms if len(t) >= 2]
    chosen = informative[:16] if informative else raw_terms[:12]
    unique_terms = list(dict.fromkeys(chosen))
    escaped = ['"' + term.replace('"', '""') + '"' for term in unique_terms]
    return " OR ".join(escaped)


class _VectorIndexCache:
    """In-memory L2-normalized float32 matrix for instant (<5ms) cosine similarity search."""

    def __init__(self, db: HarnessDB) -> None:
        self.db = db
        self._lock = threading.RLock()
        self._dirty = True
        # Each dimension is an independent vector space. Rows for one chat
        # form a contiguous slice, so a scoped query does no cross-chat matmul.
        self._matrices: dict[int, tuple[list[str], np.ndarray, dict[str, tuple[int, int]]]] = {}

    def invalidate(self) -> None:
        with self._lock:
            self._dirty = True

    def _reload_locked(self) -> None:
        rows = self.db.connect().execute(
            """
            SELECT mv.entry_id, mv.dimension, mv.vector_blob, me.session_key
            FROM memory_vectors mv
            INNER JOIN memory_entries me ON me.entry_id = mv.entry_id
            WHERE me.is_retracted = 0
            ORDER BY me.session_key, mv.entry_id
            """
        )
        groups: dict[int, list[tuple[str, str, np.ndarray]]] = {}
        for row in rows:
            dim = int(row["dimension"])
            blob = row["vector_blob"]
            if dim <= 0 or not isinstance(blob, (bytes, bytearray, memoryview)) or len(blob) != dim * 4:
                continue
            arr = np.frombuffer(blob, dtype="<f4")
            if np.isfinite(arr).all():
                groups.setdefault(dim, []).append((str(row["session_key"]), str(row["entry_id"]), arr))

        self._matrices.clear()
        for dim, entries in groups.items():
            ids = []
            bounds: dict[str, tuple[int, int]] = {}
            for i, (session, eid, _) in enumerate(entries):
                start = bounds[session][0] if session in bounds else i
                bounds[session] = (start, i + 1)
                ids.append(eid)
            matrix = np.vstack([arr for _, _, arr in entries])
            norms = np.linalg.norm(matrix, axis=1, keepdims=True)
            matrix /= np.where(norms > 1e-12, norms, 1.0)
            self._matrices[dim] = (ids, matrix, bounds)
        self._dirty = False

    def search(
        self,
        query_vec: Sequence[float] | np.ndarray,
        *,
        top_k: int = 20,
        session_key: str = "",
    ) -> list[tuple[str, float]]:
        with self._lock:
            if self._dirty:
                self._reload_locked()
            q = np.asarray(query_vec, dtype=np.float32).reshape(-1)
            index = self._matrices.get(len(q))
            if index is None:
                return []
            ids, matrix, bounds = index
            start, stop = bounds.get(session_key, (0, 0)) if session_key else (0, len(ids))
            q_norm = float(np.linalg.norm(q))
            if start == stop or not np.isfinite(q_norm) or q_norm <= 1e-12:
                return []
            scores = matrix[start:stop] @ (q / q_norm)
            n = len(scores)
            k = min(max(1, int(top_k)), n)
            if k < n:
                idx = np.argpartition(scores, -k)[-k:]
                idx = idx[np.argsort(scores[idx])[::-1]]
            else:
                idx = np.argsort(scores)[::-1]
            return [(ids[start + i], float(scores[i])) for i in idx]

    @property
    def size(self) -> int:
        with self._lock:
            if self._dirty:
                self._reload_locked()
            return sum(len(index[0]) for index in self._matrices.values())


class MemoryEngine:
    """3-layer memory store with host-enforced C4 ACL, hybrid retrieval, and C5 fast profiles."""

    def __init__(
        self,
        db: HarnessDB,
        *,
        embedding_client: EmbeddingClientProtocol | None = None,
        embedding_model: str = "embedding",
    ) -> None:
        self.db = db
        self.embedding_client = embedding_client
        self.embedding_model = embedding_model
        self._vector_cache = _VectorIndexCache(db)
        self._stale_lock = threading.Lock()
        self._stale_profile_ids: set[str] = set()

    def invalidate_vector_cache(self) -> None:
        self._vector_cache.invalidate()

    # ------------------------------------------------------------------
    # Layer 1: Exact Pinned Core Memory & C4 Host-Enforced Owner ACL
    # ------------------------------------------------------------------

    def list_pinned_facts(
        self,
        session_key: SessionKey | str | None = None,
        *,
        active_only: bool = True,
    ) -> list[PinnedFact]:
        conn = self.db.connect()
        clauses: list[str] = []
        params: list[Any] = []
        if session_key is not None:
            clauses.append("session_key = ?")
            params.append(_canon_session_str(session_key))
        if active_only:
            clauses.append("is_active = 1")
        where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        rows = conn.execute(
            f"""
            SELECT id, session_key, alias, content, authority, source_msg_id, created_at, updated_at
            FROM pinned_facts
            {where_sql}
            ORDER BY created_at ASC, id ASC
            """,
            params,
        ).fetchall()
        return [
            PinnedFact(
                fact_id=str(row["id"]),
                session_key=str(row["session_key"]),
                key=str(row["alias"] or ""),
                content=str(row["content"]),
                authority=str(row["authority"] or "owner_pinned"),
                source_msg_id=str(row["source_msg_id"] or "") or None,
                created_at=float(row["created_at"]),
                updated_at=float(row["updated_at"]),
            )
            for row in rows
        ]

    def _visible_pins(self, session_key: SessionKey | str | None) -> list[PinnedFact]:
        """Read local pins and explicitly shared pins without widening management scope."""
        facts = self.list_pinned_facts(session_key)
        if session_key is not None and _canon_session_str(session_key) != "global":
            facts.extend(self.list_pinned_facts("global"))
        return facts

    def get_pinned_block(self, session_key: SessionKey | str) -> str:
        """Return byte-stable deterministic text of active pinned facts for a session."""
        facts = self.list_pinned_facts(session_key)
        if not facts:
            return ""
        lines = ["<pinned_memory>"]
        for f in facts:
            prefix = f"[{f.key}] " if f.key else ""
            lines.append(f"- ({f.authority}) {prefix}{f.content}")
        lines.append("</pinned_memory>")
        return "\n".join(lines)

    def add_pinned_fact(
        self,
        session_key: SessionKey | str,
        content: str,
        *,
        alias: str = "",
        created_by: str = "admin",
        source_msg_id: str = "",
        authority: str = "owner_pinned",
    ) -> PinnedFact:
        """Direct administrative write (for GUI / migration / verified host call)."""
        sk = _canon_session_str(session_key)
        clean_content = str(content or "").strip()
        if not sk:
            raise ValueError("session_key is required")
        if not clean_content:
            raise ValueError("content is required")
        clean_alias = str(alias or "").strip()
        now = time.time()
        source_hash = hashlib.sha256(f"{sk}|{clean_alias}|{clean_content}".encode("utf-8")).hexdigest()
        fact_id = f"pin_{source_hash[:16]}"
        entry_id = f"pin_entry:{fact_id}"

        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO pinned_facts (
                    id, session_key, alias, content, authority,
                    created_by, source_msg_id, created_at, updated_at, is_active, source_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
                ON CONFLICT(source_hash) DO UPDATE SET
                    alias=CASE WHEN excluded.alias != '' THEN excluded.alias ELSE pinned_facts.alias END,
                    content=excluded.content,
                    is_active=1,
                    updated_at=excluded.updated_at,
                    source_msg_id=CASE WHEN excluded.source_msg_id != '' THEN excluded.source_msg_id ELSE pinned_facts.source_msg_id END
                """,
                (
                    fact_id,
                    sk,
                    clean_alias,
                    clean_content,
                    authority,
                    str(created_by),
                    str(source_msg_id),
                    now,
                    now,
                    source_hash,
                ),
            )
            conn.execute(
                """
                INSERT INTO memory_entries (
                    entry_id, entry_type, session_key, person_id, scope_type, scope_id,
                    fact_key, content, normalized_content, authority, stability, confidence,
                    valid_from, valid_to, created_at, updated_at, is_retracted, source, metadata_json
                ) VALUES (?, 'owner_pinned', ?, '', 'chat', ?, ?, ?, ?, ?, 'permanent', 1.0, ?, NULL, ?, ?, 0, 'owner_pinned', ?)
                ON CONFLICT(entry_id) DO UPDATE SET
                    fact_key=excluded.fact_key,
                    content=excluded.content,
                    normalized_content=excluded.normalized_content,
                    is_retracted=0,
                    retracted_at=NULL,
                    retract_reason=NULL,
                    updated_at=excluded.updated_at
                """,
                (
                    entry_id,
                    sk,
                    sk,
                    clean_alias,
                    clean_content,
                    clean_content.lower(),
                    authority,
                    now,
                    now,
                    now,
                    json.dumps({"alias": clean_alias, "pinned_id": fact_id}, ensure_ascii=False),
                ),
            )
            conn.execute("DELETE FROM memory_fts WHERE entry_id = ?", (entry_id,))
            fts_text = f"{clean_alias} {clean_content}".strip()
            conn.execute(
                """
                INSERT INTO memory_fts (entry_id, session_key, person_id, authority, content, tokens)
                VALUES (?, ?, '', ?, ?, ?)
                """,
                (entry_id, sk, authority, fts_text, tokenize_for_fts(fts_text)),
            )

        # Durable readback verification from SQLite.
        row = self.db.connect().execute(
            """
            SELECT id, session_key, alias, content, authority, source_msg_id, created_at, updated_at
            FROM pinned_facts
            WHERE source_hash = ? AND is_active = 1
            """,
            (source_hash,),
        ).fetchone()
        if row is None or str(row["content"]) != clean_content or str(row["session_key"]) != sk:
            raise RuntimeError("pinned_fact_readback_verification_failed")

        return PinnedFact(
            fact_id=str(row["id"]),
            session_key=str(row["session_key"]),
            key=str(row["alias"] or ""),
            content=str(row["content"]),
            authority=str(row["authority"]),
            source_msg_id=str(row["source_msg_id"] or "") or None,
            created_at=float(row["created_at"]),
            updated_at=float(row["updated_at"]),
        )

    def retract_pinned_fact(
        self, fact_id: str, reason: str = "", *, session_key: SessionKey | str | None = None
    ) -> bool:
        fid = str(fact_id or "").strip()
        if not fid:
            return False
        now = time.time()
        entry_id = f"pin_entry:{fid}"
        sk = _canon_session_str(session_key) if session_key is not None else None
        with self.db.transaction() as conn:
            cur = conn.execute(
                """UPDATE pinned_facts SET is_active = 0, updated_at = ?
                   WHERE id = ? AND is_active = 1 AND (? IS NULL OR session_key = ?)""",
                (now, fid, sk, sk),
            )
            if not cur.rowcount:
                return False
            conn.execute(
                """
                UPDATE memory_entries
                SET is_retracted = 1, retracted_at = ?, retract_reason = ?, valid_to = ?, updated_at = ?
                WHERE entry_id = ?
                """,
                (now, str(reason or "retracted"), now, now, entry_id),
            )
            conn.execute("DELETE FROM memory_fts WHERE entry_id = ?", (entry_id,))
        self._vector_cache.invalidate()
        return True

    @staticmethod
    def verify_owner_memory_acl(ctx: ToolContext) -> tuple[bool, str, InboundEvent | None]:
        """Enforce C4 Host Owner ACL strictly from ToolContext (never trusting LLM args).

        Rules:
        - ``ctx.owner_qq`` must be configured.
        - Must have an authentic current-turn ``InboundEvent`` in ``ctx.inbound_batch`` where
          ``ev.sender_id == ctx.owner_qq`` AND ``ev.sender_role == "owner"``.
        - In group chats (``ctx.session_key.is_group``): the owner's inbound event MUST have
          real first-level ``mentions_bot == True``.
        - In private chats (``ctx.session_key.is_private``): ``session_key.chat_id`` MUST equal
          ``ctx.owner_qq`` (no ``@bot`` required).
        """
        owner_qq = str(ctx.owner_qq or "").strip()
        if not owner_qq:
            return False, "owner_qq_not_configured", None
        if not ctx.inbound_batch:
            return False, "no_inbound_event_in_turn", None

        owner_events = [
            ev
            for ev in ctx.inbound_batch
            if not ev.context_only
            and ev.session_key == ctx.session_key
            and str(ev.sender_id).strip() == owner_qq
            and ev.sender_role == "owner"
        ]
        if not owner_events:
            return False, "sender_is_not_owner", None

        if ctx.session_key.is_private:
            if ctx.session_key.chat_id != owner_qq:
                return False, "private_session_not_owner", None
            return True, "ok", owner_events[-1]

        # Group session: require authentic first-level @bot from owner.
        at_bot_owner_events = [ev for ev in owner_events if ev.mentions_bot]
        if not at_bot_owner_events:
            return False, "group_owner_must_mention_bot", None
        return True, "ok", at_bot_owner_events[-1]

    def upsert_owner_pinned(
        self,
        ctx: ToolContext,
        content: str,
        *,
        alias: str = "",
    ) -> dict[str, Any]:
        """Host-ACL-gated owner pinned memory upsert with strict session scope & readback."""
        allowed, reason, owner_ev = self.verify_owner_memory_acl(ctx)
        if not allowed or owner_ev is None:
            return {
                "ok": False,
                "error": "owner_acl_denied",
                "reason": reason,
                "verified_readback": False,
            }

        clean_content = str(content or "").strip()
        if not clean_content:
            return {
                "ok": False,
                "error": "empty_content",
                "reason": "memory content must be non-empty",
                "verified_readback": False,
            }

        fact = self.add_pinned_fact(
            ctx.session_key,
            clean_content,
            alias=alias,
            created_by=owner_ev.sender_id,
            source_msg_id=owner_ev.msg_id,
            authority="owner_pinned",
        )
        return {
            "ok": True,
            "verified_readback": True,
            "fact_id": fact.fact_id,
            "session_key": fact.session_key,
            "alias": fact.key,
            "content": fact.content,
            "authority": fact.authority,
            "source_msg_id": fact.source_msg_id,
        }

    def match_exact_aliases(
        self,
        session_key: SessionKey | str,
        inbound_batch: Sequence[InboundEvent],
    ) -> list[str]:
        """Deterministic Layer 1 exact alias/convention lookup for tail `<turn_context>`."""
        combined_text = "\n".join(ev.text for ev in inbound_batch if ev.text).strip()
        if not combined_text:
            return []
        text_lower = combined_text.lower()
        hits: list[str] = []
        seen: set[str] = set()

        # 1. Active pinned facts for this session (exact alias match or key token match).
        for fact in self._visible_pins(session_key):
            matched = False
            if fact.key and fact.key.lower() in text_lower:
                matched = True
            else:
                # Check quoted / alphanumeric identifiers inside pinned content (e.g., team acronyms or nicknames).
                for token in re.findall(r"[A-Za-z0-9_]{2,20}|[“\"「]([^”\"」]{1,16})[”\"」]", fact.content):
                    cand = token.strip()
                    if cand and len(cand) >= 2 and cand.lower() in text_lower:
                        matched = True
                        break
            if matched:
                line = f"[pinned:{fact.key or fact.fact_id}] {fact.content}"
                if line not in seen:
                    seen.add(line)
                    hits.append(line)

        # 2. Match both the alias and the name in this chat, never the admin snapshot.
        conn = self.db.connect()
        sk = _canon_session_str(session_key)
        alias_rows = conn.execute(
            """
            SELECT pa.alias, pp.user_id, sp.canonical_name
            FROM person_aliases pa
            JOIN person_profiles pp ON pp.person_id = pa.person_id
            JOIN session_person_profiles sp ON sp.person_id = pa.person_id AND sp.session_key = ?
            WHERE pa.group_id IN (?, ?) AND LENGTH(pa.alias) >= 2
            """,
            (sk, sk, _legacy_group_id(sk)),
        ).fetchall()
        for row in alias_rows:
            al = str(row["alias"] or "").strip()
            if not al or al.lower() not in text_lower:
                continue
            uid = str(row["user_id"] or "")
            cname = str(row["canonical_name"] or "")
            line = f"[alias] {al} -> {cname}" + (f" (QQ {uid})" if uid else "")
            if line not in seen:
                seen.add(line)
                hits.append(line)
            if len(hits) >= 8:
                break

        return hits[:8]

    # ------------------------------------------------------------------
    # Layer 2 & 3: Bi-temporal Facts, Hybrid FTS5 + Numpy Cosine, Episodes
    # ------------------------------------------------------------------

    def upsert_fact(
        self,
        *,
        content: str,
        session_key: SessionKey | str = "",
        person_id: str = "",
        scope_type: str = "chat",
        scope_id: str = "",
        fact_key: str = "",
        authority: str = "summary_derived",
        stability: str = "stable",
        confidence: float = 1.0,
        valid_from: float | None = None,
        valid_to: float | None = None,
        source: str = "harness",
        metadata: dict[str, Any] | None = None,
        vector: Sequence[float] | None = None,
        entry_id: str | None = None,
    ) -> dict[str, Any]:
        """Insert or update a bi-temporal memory entry with an optional dense embedding vector."""
        clean_content = str(content or "").strip()
        if not clean_content:
            raise ValueError("content must be non-empty")
        auth = authority if authority in VALID_AUTHORITIES else "summary_derived"
        sk = _canon_session_str(session_key) if session_key else ""
        pid = str(person_id or "").strip()
        sid = str(scope_id or sk or pid).strip()
        now = time.time()
        eid = entry_id or f"mem_{uuid.uuid4().hex[:16]}"
        v_from = float(valid_from) if valid_from is not None else now
        v_to = float(valid_to) if valid_to is not None else None

        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO memory_entries (
                    entry_id, entry_type, session_key, person_id, scope_type, scope_id,
                    fact_key, content, normalized_content, authority, stability, confidence,
                    valid_from, valid_to, created_at, updated_at, is_retracted, source, metadata_json
                ) VALUES (?, 'fact_claim', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)
                ON CONFLICT(entry_id) DO UPDATE SET
                    session_key=excluded.session_key,
                    person_id=excluded.person_id,
                    fact_key=excluded.fact_key,
                    content=excluded.content,
                    normalized_content=excluded.normalized_content,
                    authority=excluded.authority,
                    stability=excluded.stability,
                    confidence=excluded.confidence,
                    valid_from=excluded.valid_from,
                    valid_to=excluded.valid_to,
                    is_retracted=0,
                    retracted_at=NULL,
                    retract_reason=NULL,
                    updated_at=excluded.updated_at,
                    metadata_json=excluded.metadata_json
                """,
                (
                    eid,
                    sk,
                    pid,
                    str(scope_type or "chat"),
                    sid,
                    str(fact_key or ""),
                    clean_content,
                    clean_content.lower(),
                    auth,
                    str(stability or "stable"),
                    float(confidence),
                    v_from,
                    v_to,
                    now,
                    now,
                    str(source or "harness"),
                    json.dumps(metadata or {}, ensure_ascii=False, default=str),
                ),
            )
            conn.execute("DELETE FROM memory_fts WHERE entry_id = ?", (eid,))
            fts_text = f"{fact_key} {clean_content}".strip()
            conn.execute(
                """
                INSERT INTO memory_fts (entry_id, session_key, person_id, authority, content, tokens)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (eid, sk, pid, auth, fts_text, tokenize_for_fts(fts_text)),
            )
            if vector is not None:
                arr = np.asarray(vector, dtype=np.float32).reshape(-1)
                norm = float(np.linalg.norm(arr))
                if np.isfinite(norm) and norm > 1e-12:
                    arr = arr / norm
                    conn.execute(
                        """
                        INSERT INTO memory_vectors (entry_id, dimension, model, vector_blob, updated_at)
                        VALUES (?, ?, ?, ?, ?)
                        ON CONFLICT(entry_id) DO UPDATE SET
                            dimension=excluded.dimension,
                            model=excluded.model,
                            vector_blob=excluded.vector_blob,
                            updated_at=excluded.updated_at
                        """,
                        (eid, int(arr.shape[0]), self.embedding_model, arr.astype("<f4").tobytes(), now),
                    )
        # Reusing an ID can move or restore a retained vector without replacing it.
        if vector is not None or entry_id is not None:
            self._vector_cache.invalidate()
        return {
            "ok": True,
            "entry_id": eid,
            "session_key": sk,
            "person_id": pid,
            "authority": auth,
            "content": clean_content,
            "valid_from": v_from,
            "valid_to": v_to,
        }

    async def upsert_fact_async(
        self,
        *,
        content: str,
        embed: bool = True,
        lane: str = "background",
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Async variant that optionally computes an embedding vector via the configured client."""
        vec: list[float] | None = kwargs.pop("vector", None)
        if vec is None and embed and self.embedding_client is not None:
            try:
                vec = await self.embedding_client.embed_one(content, lane=lane)
            except Exception:
                vec = None
        return self.upsert_fact(content=content, vector=vec, **kwargs)

    def retract_entry(
        self,
        entry_id: str,
        *,
        reason: str = "retracted",
        session_key: SessionKey | str | None = None,
    ) -> bool:
        """Retract a memory entry or pinned fact (sets bi-temporal valid_to and removes from FTS)."""
        eid = str(entry_id or "").strip()
        if not eid:
            return False
        if eid.startswith("pin_"):
            return self.retract_pinned_fact(eid.removeprefix("pin_entry:"), reason=reason, session_key=session_key)
        now = time.time()
        sk = _canon_session_str(session_key) if session_key else None
        with self.db.transaction() as conn:
            if sk:
                cur = conn.execute(
                    """
                    UPDATE memory_entries
                    SET is_retracted = 1, retracted_at = ?, retract_reason = ?, valid_to = ?, updated_at = ?
                    WHERE entry_id = ? AND is_retracted = 0 AND session_key = ?
                    """,
                    (now, str(reason), now, now, eid, sk),
                )
            else:
                cur = conn.execute(
                    """
                    UPDATE memory_entries
                    SET is_retracted = 1, retracted_at = ?, retract_reason = ?, valid_to = ?, updated_at = ?
                    WHERE entry_id = ? AND is_retracted = 0
                    """,
                    (now, str(reason), now, now, eid),
                )
            if not cur.rowcount:
                return False
            conn.execute("DELETE FROM memory_fts WHERE entry_id = ?", (eid,))
        # A reader rebuilding on another connection must see the committed withdrawal.
        self._vector_cache.invalidate()
        return True

    def _is_valid_at(self, row: Any, as_of: float | None) -> bool:
        if as_of is None:
            return True
        vf = row["valid_from"]
        vt = row["valid_to"]
        if vf is not None and float(vf) > as_of:
            return False
        if vt is not None and float(vt) < as_of:
            return False
        return True

    def search(
        self,
        query: str,
        *,
        session_key: SessionKey | str | None = None,
        person_id: str | None = None,
        limit: int = 8,
        include_episodes: bool = True,
        as_of: float | None = None,
        query_vector: Sequence[float] | np.ndarray | None = None,
    ) -> list[dict[str, Any]]:
        """Hybrid 3-layer search: Layer 1 exact pinned + Layer 2 FTS5 & numpy cosine + episodes."""
        q = str(query or "").strip()
        if not q:
            return []
        sk = _canon_session_str(session_key) if session_key else ""
        pid = str(person_id or "").strip()
        safe_limit = max(1, min(50, int(limit)))
        q_lower = q.lower()
        conn = self.db.connect()

        scored: dict[str, dict[str, Any]] = {}

        # --- Layer 1: Exact pinned facts match (always top priority) ---
        for fact in self._visible_pins(sk or None):
            alias_match = bool(fact.key and (fact.key.lower() in q_lower or q_lower in fact.key.lower()))
            content_match = q_lower in fact.content.lower()
            if alias_match or content_match:
                score = 2.5 if alias_match else 2.0
                scored[fact.fact_id] = {
                    "id": fact.fact_id,
                    "layer": "pinned",
                    "entry_type": "owner_pinned",
                    "session_key": fact.session_key,
                    "person_id": "",
                    "alias": fact.key,
                    "content": fact.content,
                    "authority": fact.authority,
                    "confidence": 1.0,
                    "score": round(score, 4),
                    "updated_at": fact.updated_at,
                }

        # --- Layer 2A: SQLite FTS5 lexical match ---
        fts_query = _build_fts_query(q)
        fts_scores: dict[str, float] = {}
        if fts_query:
            try:
                fts_rows = conn.execute(
                    """
                    SELECT entry_id, bm25(memory_fts) AS rank
                    FROM memory_fts
                    WHERE memory_fts MATCH ? AND (? = '' OR session_key = ?)
                    ORDER BY rank ASC
                    LIMIT 60
                    """,
                    (fts_query, sk, sk),
                ).fetchall()
                for rank_idx, r in enumerate(fts_rows):
                    eid = str(r["entry_id"])
                    fts_scores[eid] = 1.0 / (1.0 + 0.15 * rank_idx)
            except Exception:
                pass

        # Substring fallback for short or exact queries if FTS returned few candidates.
        if len(fts_scores) < safe_limit:
            like = f"%{q}%"
            sub_rows = conn.execute(
                """
                SELECT entry_id FROM memory_entries
                WHERE is_retracted = 0 AND (content LIKE ? OR fact_key LIKE ?)
                  AND (? = '' OR session_key = ?)
                ORDER BY updated_at DESC
                LIMIT 30
                """,
                (like, like, sk, sk),
            ).fetchall()
            for r in sub_rows:
                eid = str(r["entry_id"])
                fts_scores.setdefault(eid, 0.65)

        # --- Layer 2B: In-memory numpy float32 cosine similarity ---
        vec_scores: dict[str, float] = {}
        if query_vector is not None:
            for eid, cos in self._vector_cache.search(query_vector, top_k=40, session_key=sk):
                if cos > 0.0:
                    vec_scores[eid] = cos

        candidate_ids = list(dict.fromkeys(list(fts_scores.keys()) + list(vec_scores.keys())))
        if candidate_ids:
            placeholders = ",".join("?" for _ in candidate_ids)
            entry_rows = conn.execute(
                f"SELECT * FROM memory_entries WHERE entry_id IN ({placeholders}) AND is_retracted = 0",
                candidate_ids,
            ).fetchall()
            for row in entry_rows:
                if not self._is_valid_at(row, as_of):
                    continue
                row_sk = str(row["session_key"] or "")
                row_pid = str(row["person_id"] or "")
                if sk and row_sk != sk:
                    continue
                if pid and row_pid and row_pid != pid:
                    continue

                eid = str(row["entry_id"])
                if eid.startswith("pin_entry:") and eid[len("pin_entry:") :] in scored:
                    continue

                f_s = fts_scores.get(eid, 0.0)
                v_s = vec_scores.get(eid, 0.0)
                if vec_scores:
                    base_score = 0.55 * v_s + 0.45 * f_s
                else:
                    base_score = f_s
                if q_lower in str(row["content"]).lower():
                    base_score += 0.35
                auth = str(row["authority"] or "summary_derived")
                weight = AUTHORITY_WEIGHT.get(auth, 1.0)
                conf = float(row["confidence"] if row["confidence"] is not None else 1.0)
                final_score = base_score * weight * max(0.25, min(1.5, conf))

                scored[eid] = {
                    "id": eid,
                    "layer": "hybrid" if v_s > 0 else "fts",
                    "entry_type": str(row["entry_type"]),
                    "session_key": row_sk,
                    "person_id": row_pid,
                    "fact_key": str(row["fact_key"] or ""),
                    "content": str(row["content"]),
                    "authority": auth,
                    "stability": str(row["stability"] or ""),
                    "confidence": conf,
                    "valid_from": row["valid_from"],
                    "valid_to": row["valid_to"],
                    "score": round(final_score, 4),
                    "updated_at": float(row["updated_at"]),
                }

        # --- Optional Episodes lookup ---
        if include_episodes:
            like = f"%{q}%"
            if sk:
                ep_rows = conn.execute(
                    """
                    SELECT * FROM episodes
                    WHERE session_key = ?
                      AND (title LIKE ? OR summary LIKE ? OR keywords_json LIKE ?)
                    ORDER BY COALESCE(event_time_start, created_at) DESC
                    LIMIT 10
                    """,
                    (sk, like, like, like),
                ).fetchall()
            else:
                ep_rows = conn.execute(
                    """
                    SELECT * FROM episodes
                    WHERE title LIKE ? OR summary LIKE ? OR keywords_json LIKE ?
                    ORDER BY COALESCE(event_time_start, created_at) DESC
                    LIMIT 10
                    """,
                    (like, like, like),
                ).fetchall()
            for row in ep_rows:
                ep_id = f"episode:{row['episode_id']}"
                scored[ep_id] = {
                    "id": ep_id,
                    "layer": "episode",
                    "entry_type": "episode",
                    "session_key": str(row["session_key"] or ""),
                    "person_id": "",
                    "title": str(row["title"]),
                    "content": f"{row['title']}: {row['summary']}",
                    "authority": "summary_derived",
                    "confidence": float(row["confidence"] or 1.0),
                    "event_time_start": row["event_time_start"],
                    "event_time_end": row["event_time_end"],
                    "score": 0.9,
                    "updated_at": float(row["updated_at"]),
                }

        ranked = sorted(scored.values(), key=lambda x: (x["score"], x["updated_at"]), reverse=True)
        return ranked[:safe_limit]

    async def search_async(
        self,
        query: str,
        *,
        session_key: SessionKey | str | None = None,
        person_id: str | None = None,
        limit: int = 8,
        include_episodes: bool = True,
        as_of: float | None = None,
        embed_timeout_s: float = 1.5,
    ) -> list[dict[str, Any]]:
        """Hybrid async search embedding the query when an embedding client is active, with fast FTS5 fallback."""
        q_vec: list[float] | None = None
        if self.embedding_client is not None and self._vector_cache.size > 0:
            try:
                q_vec = await asyncio.wait_for(
                    self.embedding_client.embed_one(query, lane="foreground"),
                    timeout=embed_timeout_s,
                )
            except Exception:
                q_vec = None
        return self.search(
            query,
            session_key=session_key,
            person_id=person_id,
            limit=limit,
            include_episodes=include_episodes,
            as_of=as_of,
            query_vector=q_vec,
        )

    def add_episode(
        self,
        *,
        title: str,
        summary: str,
        session_key: SessionKey | str = "",
        event_time_start: float | None = None,
        event_time_end: float | None = None,
        participants: list[str] | None = None,
        keywords: list[str] | None = None,
        evidence_ids: list[str] | None = None,
        confidence: float = 0.9,
        source: str = "sleep_time",
    ) -> str:
        now = time.time()
        eid = f"ep_{uuid.uuid4().hex[:16]}"
        sk = _canon_session_str(session_key) if session_key else ""
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO episodes (
                    episode_id, session_key, source, title, summary,
                    event_time_start, event_time_end, participants_json,
                    keywords_json, evidence_ids_json, confidence, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    eid,
                    sk,
                    str(source),
                    str(title).strip(),
                    str(summary).strip(),
                    event_time_start,
                    event_time_end,
                    json.dumps(participants or [], ensure_ascii=False),
                    json.dumps(keywords or [], ensure_ascii=False),
                    json.dumps(evidence_ids or [], ensure_ascii=False),
                    float(confidence),
                    now,
                    now,
                ),
            )
        return eid

    def list_episodes(self, *, session_key: SessionKey | str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        safe_limit = max(1, min(200, int(limit)))
        conn = self.db.connect()
        if session_key:
            sk = _canon_session_str(session_key)
            rows = conn.execute(
                """
                SELECT * FROM episodes
                WHERE session_key = ?
                ORDER BY COALESCE(event_time_start, created_at) DESC
                LIMIT ?
                """,
                (sk, safe_limit),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT * FROM episodes
                ORDER BY COALESCE(event_time_start, created_at) DESC
                LIMIT ?
                """,
                (safe_limit,),
            ).fetchall()
        return [
            {
                "episode_id": str(r["episode_id"]),
                "session_key": str(r["session_key"]),
                "title": str(r["title"]),
                "summary": str(r["summary"]),
                "event_time_start": r["event_time_start"],
                "event_time_end": r["event_time_end"],
                "participants": json.loads(r["participants_json"] or "[]"),
                "keywords": json.loads(r["keywords_json"] or "[]"),
                "confidence": float(r["confidence"] or 1.0),
                "updated_at": float(r["updated_at"]),
            }
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Layer 3: Non-Blocking Person Profiles (C5 1.5s Cap + SWR)
    # ------------------------------------------------------------------

    def _mark_stale(self, person_id: str) -> None:
        with self._stale_lock:
            self._stale_profile_ids.add(person_id)

    def pop_stale_profile_ids(self) -> list[str]:
        with self._stale_lock:
            ids = sorted(self._stale_profile_ids)
            self._stale_profile_ids.clear()
            return ids

    def person_id_for_user(self, user_id: str, *, platform: str = "qq") -> str | None:
        """Resolve identity without matching another person's nickname or loading any biography."""
        row = self.db.connect().execute(
            """SELECT person_id FROM person_profiles WHERE platform = ? AND user_id = ?
               ORDER BY updated_at DESC, person_id LIMIT 1""",
            (platform, user_id),
        ).fetchone()
        return str(row["person_id"]) if row else None

    def get_session_profile_by_id(
        self, session_key: SessionKey | str, person_id: str
    ) -> dict[str, Any] | None:
        """Indexed lookup for host-resolved identities, independent of nicknames and aliases."""
        sk = SessionKey.parse(session_key).canonical
        row = self.db.connect().execute(
            """SELECT sp.*, p.platform, p.user_id
               FROM session_person_profiles sp JOIN person_profiles p ON p.person_id = sp.person_id
               WHERE sp.session_key = ? AND sp.person_id = ?""",
            (sk, person_id),
        ).fetchone()
        return self._hydrate_profile_row(row, now=time.time(), sk=sk) if row else None

    def upsert_person_profile(
        self,
        *,
        person_id: str,
        user_id: str = "",
        canonical_name: str = "",
        profile_text: str = "",
        manual_override: str | None = None,
        aliases: list[str] | None = None,
        group_cards: dict[str, str] | None = None,
        platform: str = "qq",
        ttl_seconds: float = 86400.0,
        source_note: str = "harness",
        session_key: SessionKey | str | None = None,
    ) -> dict[str, Any]:
        session = SessionKey.parse(session_key) if session_key is not None else None
        sk = session.canonical if session else ""
        now = time.time()
        expires_at = now + max(60.0, float(ttl_seconds))
        with self.db.transaction() as conn:
            identity = conn.execute(
                "SELECT * FROM person_profiles WHERE person_id = ?",
                (person_id,),
            ).fetchone()
            eff_uid = user_id or (str(identity["user_id"]) if identity else "")
            existing = identity
            if session:
                if identity and (identity["platform"] != platform or identity["user_id"] != eff_uid):
                    raise ValueError("Profile identity mismatch")
                existing = conn.execute(
                    "SELECT * FROM session_person_profiles WHERE session_key = ? AND person_id = ?",
                    (sk, person_id),
                ).fetchone()
                if group_cards is not None:
                    group_cards = {k: v for k, v in group_cards.items() if session.is_group and k == session.chat_id}
            new_ver = (int(existing["profile_version"]) + 1) if existing else 1
            eff_override = (
                str(manual_override)
                if manual_override is not None
                else (str(existing["manual_override"]) if existing else "")
            )
            eff_cards = (
                group_cards
                if group_cards is not None
                else (json.loads(existing["group_cards_json"] or "{}") if existing else {})
            )
            eff_text = profile_text or (str(existing["profile_text"]) if existing else "")
            eff_name = canonical_name or (str(existing["canonical_name"]) if existing else eff_uid)
            if session:
                # Create a bare directory entry, without publishing a chat name or summary.
                conn.execute(
                    """INSERT OR IGNORE INTO person_profiles (person_id, platform, user_id, updated_at, source_note)
                       VALUES (?, ?, ?, ?, 'identity')""",
                    (person_id, platform, eff_uid, now),
                )
                table = "session_person_profiles"
                keys = "session_key, person_id"
                values = (sk, person_id)
            else:
                table = "person_profiles"
                keys = "person_id, platform, user_id"
                values = (person_id, platform, eff_uid)
            # Only fixed table and column names are interpolated. All profile data is bound.
            conn.execute(
                f"""
                INSERT INTO {table} (
                    {keys}, canonical_name, group_cards_json, profile_text, manual_override,
                    profile_version, updated_at, expires_at, stale, source_note
                ) VALUES ({", ".join("?" for _ in values)}, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                ON CONFLICT DO UPDATE SET
                    {"" if session else "platform=excluded.platform, user_id=excluded.user_id,"}
                    canonical_name=excluded.canonical_name,
                    group_cards_json=excluded.group_cards_json,
                    profile_text=excluded.profile_text,
                    manual_override=excluded.manual_override,
                    profile_version=excluded.profile_version,
                    updated_at=excluded.updated_at,
                    expires_at=excluded.expires_at,
                    stale=0,
                    source_note=excluded.source_note
                """,
                (
                    *values,
                    eff_name,
                    json.dumps(eff_cards, ensure_ascii=False),
                    eff_text,
                    eff_override,
                    new_ver,
                    now,
                    expires_at,
                    source_note,
                ),
            )
            # Use canonical group:/private: keys in the legacy group_id column.
            # Legacy numeric aliases require a matching group profile. Unattributed ones stay admin-only.
            for al in aliases or []:
                al_clean = str(al).strip()
                if al_clean:
                    conn.execute(
                        """
                        INSERT INTO person_aliases (person_id, alias, group_id, first_seen, last_seen)
                        VALUES (?, ?, ?, ?, ?)
                        ON CONFLICT(person_id, alias, group_id) DO UPDATE SET last_seen=excluded.last_seen
                        """,
                        (person_id, al_clean, sk, now, now),
                    )
        if session:
            return self.get_session_profile_by_id(session, person_id) or {}
        return self.get_person_profile(person_id) or {}

    def _hydrate_profile_row(self, row: Any, *, now: float, sk: str | None = None) -> dict[str, Any]:
        pid = str(row["person_id"])
        alias_rows = self.db.connect().execute(
            """SELECT DISTINCT alias FROM person_aliases
               WHERE person_id = ? AND (? IS NULL OR group_id IN (?, ?)) ORDER BY last_seen DESC LIMIT 12""",
            (pid, sk, sk, _legacy_group_id(sk)),
        ).fetchall()
        aliases = [str(r["alias"]) for r in alias_rows if r["alias"]]
        try:
            group_cards = json.loads(row["group_cards_json"] or "{}")
            if not isinstance(group_cards, dict):
                group_cards = {}
        except Exception:
            group_cards = {}

        expires_at = float(row["expires_at"]) if row["expires_at"] is not None else None
        is_stale = bool(row["stale"]) or (expires_at is not None and expires_at < now)
        if is_stale:
            self._mark_stale(pid)

        manual_override = str(row["manual_override"] or "").strip()
        profile_text = str(row["profile_text"] or "").strip()
        effective_profile = manual_override if manual_override else profile_text

        return {
            "person_id": pid,
            "platform": str(row["platform"] or "qq"),
            "user_id": str(row["user_id"] or ""),
            "canonical_name": str(row["canonical_name"] or ""),
            "aliases": aliases,
            "group_cards": group_cards,
            "profile_text": profile_text,
            "manual_override": manual_override,
            "effective_profile": effective_profile,
            "profile_version": int(row["profile_version"] or 1),
            "updated_at": float(row["updated_at"]),
            "expires_at": expires_at,
            "stale": is_stale,
            "source_note": str(row["source_note"] or ""),
        }

    def get_person_profile(
        self, identifier: str, *, session_key: SessionKey | str | None = None
    ) -> dict[str, Any] | None:
        """Read one chat's profile. Omitting session_key selects the administrative projection."""
        ident = str(identifier or "").strip()
        if not ident:
            return None
        now = time.time()
        conn = self.db.connect()
        if session_key is not None:
            sk = SessionKey.parse(session_key).canonical
            row = conn.execute(
                """
                SELECT sp.*, p.platform, p.user_id
                FROM session_person_profiles sp JOIN person_profiles p ON p.person_id = sp.person_id
                WHERE sp.session_key = ? AND (
                    p.user_id = ? OR sp.person_id = ? OR sp.canonical_name = ? OR EXISTS (
                        SELECT 1 FROM person_aliases a WHERE a.person_id = sp.person_id
                        AND a.group_id IN (sp.session_key, ?) AND a.alias = ? COLLATE NOCASE
                    )
                )
                ORDER BY (p.user_id = ?) DESC, (sp.person_id = ?) DESC, sp.updated_at DESC LIMIT 1
                """,
                (sk, ident, ident, ident, _legacy_group_id(sk), ident, ident, ident),
            ).fetchone()
            return self._hydrate_profile_row(row, now=now, sk=sk) if row else None
        row = conn.execute(
            """
            SELECT * FROM latest_person_profiles
            WHERE user_id = ? OR person_id = ? OR canonical_name = ?
            ORDER BY updated_at DESC
            LIMIT 1
            """,
            (ident, ident, ident),
        ).fetchone()
        if row is None:
            row = conn.execute(
                """
                SELECT pp.* FROM latest_person_profiles pp
                INNER JOIN person_aliases pa ON pa.person_id = pp.person_id
                WHERE LOWER(pa.alias) = LOWER(?)
                ORDER BY pa.last_seen DESC
                LIMIT 1
                """,
                (ident,),
            ).fetchone()
        if row is None:
            return None
        return self._hydrate_profile_row(row, now=now)

    async def get_person_profile_fast(
        self,
        identifier: str,
        *,
        timeout_s: float = 1.5,
        session_key: SessionKey | str | None = None,
    ) -> dict[str, Any] | None:
        """C5 hard-capped non-blocking profile reader (<=1.5s, never runs synchronous LLM)."""
        try:
            return await asyncio.wait_for(
                asyncio.to_thread(self.get_person_profile, identifier, session_key=session_key),
                timeout=max(0.05, float(timeout_s)),
            )
        except TimeoutError:
            return None

    def get_speaker_profiles_fast(
        self,
        session_key: SessionKey | str,
        user_ids: Sequence[str],
    ) -> list[PersonProfileSummary]:
        """Fast synchronous profile loader directly compatible with ``AgentLoop.profile_loader``."""
        summaries: list[PersonProfileSummary] = []
        for uid in user_ids:
            pid = self.person_id_for_user(str(uid))
            if not pid:
                continue
            prof = self.get_session_profile_by_id(session_key, pid)
            if not prof:
                # Legacy directory entries may identify a speaker, never supply unscoped text.
                legacy = self.db.connect().execute(
                    "SELECT 1 FROM person_profiles WHERE person_id = ? AND source_note != 'identity'",
                    (pid,),
                ).fetchone()
                if legacy:
                    summaries.append(PersonProfileSummary(user_id=str(uid), canonical_name=str(uid)))
                continue
            raw_summary = prof["effective_profile"]
            compact = " ".join(
                line.strip()
                for line in raw_summary.splitlines()
                if line.strip() and not line.strip().startswith("#") and line.strip() != "- 暂无"
            )
            summaries.append(
                PersonProfileSummary(
                    user_id=prof["user_id"] or str(uid),
                    canonical_name=prof["canonical_name"] or str(uid),
                    aliases=prof["aliases"][:6],
                    summary=compact[:240],
                    updated_at=prof["updated_at"],
                )
            )
        return summaries

    def list_person_profiles(self, *, limit: int = 100) -> list[dict[str, Any]]:
        safe_limit = max(1, min(500, int(limit)))
        now = time.time()
        rows = self.db.connect().execute(
            "SELECT * FROM latest_person_profiles ORDER BY updated_at DESC LIMIT ?",
            (safe_limit,),
        ).fetchall()
        return [self._hydrate_profile_row(r, now=now) for r in rows]
