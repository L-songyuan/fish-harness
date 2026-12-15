"""Optional read-only importer for migrating MaiBot & A_Memorix SQLite stores into FishHarness.

Safety guarantees:
- Opens source ``MaiBot.db`` and ``metadata.db`` strictly read-only (``mode=ro``)
  and copies them via SQLite online ``backup()`` into a temporary directory before
  reading. Source database files are NEVER modified or exclusively locked.
- Optionally imports existing dense vectors directly from A_Memorix binary files
  (``vectors.bin`` + ``vectors_ids.bin``) with zero remote embedding API calls.
- Idempotent: running multiple times produces the exact same DB state without duplicates.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import tempfile
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from fish_harness.store.db import HarnessDB, tokenize_for_fts
from fish_harness.store.emoji_store import EmojiContentError, EmojiStore


_ALIAS_QUOTED_RE = re.compile(r"[“\"「]([^”\"」]{1,24})[”\"」]\s*(?:时|代指|指代|是指|指的是)")
_ALIAS_PLAIN_RE = re.compile(r"(?:记住[：:\s]*|当.*?说)\s*([A-Za-z0-9_\u4e00-\u9fff]{1,24})\s*(?:代指|指代|是指|指的是)")


@dataclass
class MigrationReport:
    maibot_db_found: bool = False
    memorix_db_found: bool = False
    chat_sessions_mapped: int = 0
    pinned_facts_migrated: int = 0
    paragraphs_migrated: int = 0
    vectors_imported: int = 0
    vector_dimension: int = 0
    fact_claims_migrated: int = 0
    episodes_migrated: int = 0
    person_profiles_migrated: int = 0
    person_profiles_with_qq: int = 0
    person_snapshots_migrated: int = 0
    person_aliases_migrated: int = 0
    emojis_scanned: int = 0
    emojis_created: int = 0
    emojis_deduped: int = 0
    emojis_missing_file: int = 0
    emojis_invalid: int = 0
    elapsed_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _a_memorix_vector_id(key: str) -> int:
    """Compute SHA-1 big-endian int64 vector ID matching A_Memorix binary vector files."""
    digest = hashlib.sha1(key.encode("utf-8")).digest()
    val = int.from_bytes(digest[:8], byteorder="big", signed=False)
    return val & 0x7FFFFFFFFFFFFFFF


def _online_backup_readonly(src_path: Path, dst_path: Path) -> None:
    """Copy a live SQLite database read-only via SQLite's online backup API."""
    resolved = src_path.resolve()
    src_uri = f"{resolved.as_uri()}?mode=ro"
    src_conn: sqlite3.Connection | None = None
    dst_conn: sqlite3.Connection | None = None
    try:
        try:
            src_conn = sqlite3.connect(src_uri, uri=True, timeout=10.0)
        except sqlite3.OperationalError:
            src_conn = sqlite3.connect(f"{resolved.as_uri()}?mode=ro&immutable=1", uri=True, timeout=10.0)
        dst_conn = sqlite3.connect(str(dst_path), timeout=10.0)
        src_conn.backup(dst_conn, pages=500, sleep=0.002)
    finally:
        if dst_conn is not None:
            dst_conn.close()
        if src_conn is not None:
            src_conn.close()


def _parse_timestamp(value: Any, default: float) -> float:
    if value is None:
        return default
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text:
        return default
    try:
        return float(text)
    except ValueError:
        pass
    for fmt in (
        "%Y-%m-%d %H:%M:%S.%f",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%dT%H:%M:%S.%f",
        "%Y-%m-%dT%H:%M:%S",
    ):
        try:
            dt = datetime.strptime(text, fmt).replace(tzinfo=timezone.utc)
            return dt.timestamp()
        except ValueError:
            continue
    return default


def _extract_pinned_alias(content: str) -> str:
    m = _ALIAS_QUOTED_RE.search(content)
    if m:
        return m.group(1).strip()
    m = _ALIAS_PLAIN_RE.search(content)
    if m:
        return m.group(1).strip()
    return ""


def _resolve_session_key_from_source(source: str, chat_map: dict[str, str]) -> str:
    if ":" in source:
        _, suffix = source.split(":", 1)
        if suffix in chat_map:
            return chat_map[suffix]
    return ""


def _load_chat_sessions(maibot_conn: sqlite3.Connection) -> dict[str, str]:
    mapping: dict[str, str] = {}
    tables = {r[0] for r in maibot_conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if "chat_sessions" not in tables:
        return mapping
    for row in maibot_conn.execute("SELECT session_id, user_id, group_id FROM chat_sessions"):
        sid = str(row["session_id"] or "").strip()
        if not sid:
            continue
        gid = str(row["group_id"] or "").strip()
        uid = str(row["user_id"] or "").strip()
        if gid:
            mapping[sid] = f"group:{gid}"
        elif uid:
            mapping[sid] = f"private:{uid}"
    return mapping


def _load_person_info(maibot_conn: sqlite3.Connection) -> dict[str, dict[str, Any]]:
    info: dict[str, dict[str, Any]] = {}
    tables = {r[0] for r in maibot_conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if "person_info" not in tables:
        return info
    for row in maibot_conn.execute(
        "SELECT person_id, person_name, platform, user_id, user_nickname, group_cardname FROM person_info"
    ):
        pid = str(row["person_id"] or "").strip()
        if not pid:
            continue
        group_cards: dict[str, str] = {}
        raw_cards = row["group_cardname"]
        if isinstance(raw_cards, str) and raw_cards.strip():
            try:
                parsed = json.loads(raw_cards)
                if isinstance(parsed, list):
                    for item in parsed:
                        if isinstance(item, dict) and item.get("group_id") and item.get("group_cardname"):
                            group_cards[str(item["group_id"])] = str(item["group_cardname"]).strip()
                elif isinstance(parsed, dict):
                    for k, v in parsed.items():
                        if v:
                            group_cards[str(k)] = str(v).strip()
            except Exception:
                pass
        info[pid] = {
            "person_id": pid,
            "platform": str(row["platform"] or "qq").strip() or "qq",
            "user_id": str(row["user_id"] or "").strip(),
            "person_name": str(row["person_name"] or "").strip(),
            "user_nickname": str(row["user_nickname"] or "").strip(),
            "group_cards": group_cards,
        }
    return info


def _import_memorix_vectors(
    db: HarnessDB,
    vectors_root: Path,
    paragraph_hashes: set[str],
) -> tuple[int, int]:
    """Import dense vectors directly from A_Memorix binary files without remote API calls."""
    active_file = vectors_root / "active.json"
    if not active_file.is_file():
        return 0, 0
    try:
        active_data = json.loads(active_file.read_text(encoding="utf-8"))
        space_id = str(active_data.get("space_id") or "").strip()
    except Exception:
        return 0, 0
    if not space_id:
        return 0, 0

    space_dir = vectors_root / "spaces" / space_id
    para_dir = space_dir / "paragraph"
    bin_path = para_dir / "vectors.bin"
    ids_path = para_dir / "vectors_ids.bin"
    meta_path = para_dir / "vectors_metadata.json"
    if not (bin_path.is_file() and ids_path.is_file()):
        return 0, 0

    dimension = 0
    model_name = "embedding"
    known_hashes: set[str] = set(paragraph_hashes)
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(meta.get("dimension"), int) and meta["dimension"] > 0:
                dimension = int(meta["dimension"])
            fp = meta.get("embedding_fingerprint") or {}
            if isinstance(fp, dict) and fp.get("model_identifier"):
                model_name = str(fp["model_identifier"])
            for h in meta.get("known_hashes") or []:
                if isinstance(h, str) and h:
                    known_hashes.add(h)
        except Exception:
            pass

    raw_ids = np.fromfile(str(ids_path), dtype=">i8")
    n_rows = int(raw_ids.shape[0])
    if n_rows == 0:
        return 0, dimension

    vec_bytes = bin_path.stat().st_size
    bytes_per_row = vec_bytes // n_rows if n_rows > 0 else 0
    if dimension <= 0 and bytes_per_row > 0 and bytes_per_row % 4 == 0:
        dimension = bytes_per_row // 4
    if dimension <= 0:
        return 0, 0

    if bytes_per_row == dimension * 2 and vec_bytes == n_rows * dimension * 2:
        raw_vecs = np.fromfile(str(bin_path), dtype=np.float16).reshape(n_rows, dimension)
    elif bytes_per_row == dimension * 4 and vec_bytes == n_rows * dimension * 4:
        raw_vecs = np.fromfile(str(bin_path), dtype=np.float32).reshape(n_rows, dimension)
    else:
        return 0, dimension

    id_to_hash: dict[int, str] = {}
    for h in known_hashes:
        if h in paragraph_hashes:
            id_to_hash[_a_memorix_vector_id(h)] = h

    now = time.time()
    imported = 0
    batch: list[tuple[str, int, str, bytes, float]] = []
    for idx in range(n_rows):
        int_id = int(raw_ids[idx])
        para_hash = id_to_hash.get(int_id)
        if not para_hash:
            continue
        vec = raw_vecs[idx].astype(np.float32, copy=True)
        norm = float(np.linalg.norm(vec))
        if not np.isfinite(norm) or norm <= 1e-12:
            continue
        vec /= norm
        batch.append((f"para:{para_hash}", dimension, model_name, vec.astype("<f4").tobytes(), now))

    if batch:
        with db.transaction() as conn:
            conn.executemany(
                """
                INSERT INTO memory_vectors (entry_id, dimension, model, vector_blob, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(entry_id) DO UPDATE SET
                    dimension=excluded.dimension,
                    model=excluded.model,
                    vector_blob=excluded.vector_blob,
                    updated_at=excluded.updated_at
                """,
                batch,
            )
            imported = len(batch)
    return imported, dimension


def migrate_from_maibot(
    db: HarnessDB,
    emoji_store: EmojiStore,
    maibot_dir: str | Path | None = None,
    *,
    db_path: str | Path | None = None,
    memorix_dir: str | Path | None = None,
    copy_emojis: bool = True,
) -> MigrationReport:
    """Safely migrate MaiBot & A_Memorix data into FishHarness without touching live DBs.

    Pass ``maibot_dir`` (e.g. a directory containing ``data/MaiBot.db`` and optionally
    ``data/a-memorix/``) and/or explicit ``db_path`` / ``memorix_dir`` overrides.
    """
    t0 = time.perf_counter()
    report = MigrationReport()

    if maibot_dir is None and db_path is None and memorix_dir is None:
        raise ValueError("Provide at least one of maibot_dir, db_path, or memorix_dir")

    runtime_root = Path(maibot_dir).resolve() if maibot_dir is not None else (
        Path(db_path).resolve().parent.parent if db_path is not None else Path(memorix_dir).resolve().parent
    )
    maibot_db_src = Path(db_path).resolve() if db_path is not None else (runtime_root / "data" / "MaiBot.db")
    if memorix_dir is not None:
        mem_root = Path(memorix_dir).resolve()
        memorix_db_src = mem_root / "metadata" / "metadata.db"
        if not memorix_db_src.is_file() and (mem_root / "metadata.db").is_file():
            memorix_db_src = mem_root / "metadata.db"
        vectors_root = mem_root / "vectors"
    else:
        memorix_db_src = runtime_root / "data" / "a-memorix" / "metadata" / "metadata.db"
        vectors_root = runtime_root / "data" / "a-memorix" / "vectors"

    with tempfile.TemporaryDirectory(prefix="fish_harness_migrate_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        chat_map: dict[str, str] = {}
        person_info_map: dict[str, dict[str, Any]] = {}

        if maibot_db_src.is_file():
            report.maibot_db_found = True
            maibot_copy = tmp_path / "MaiBot_snapshot.db"
            _online_backup_readonly(maibot_db_src, maibot_copy)
            mconn = sqlite3.connect(str(maibot_copy))
            mconn.row_factory = sqlite3.Row
            try:
                chat_map = _load_chat_sessions(mconn)
                report.chat_sessions_mapped = len(chat_map)
                person_info_map = _load_person_info(mconn)
                if copy_emojis:
                    _migrate_emojis(mconn, emoji_store, runtime_root, report)
            finally:
                mconn.close()

        if memorix_db_src.is_file():
            report.memorix_db_found = True
            memorix_copy = tmp_path / "memorix_snapshot.db"
            _online_backup_readonly(memorix_db_src, memorix_copy)
            aconn = sqlite3.connect(str(memorix_copy))
            aconn.row_factory = sqlite3.Row
            try:
                _migrate_persons(aconn, db, person_info_map, report)
                para_hashes = _migrate_paragraphs(aconn, db, chat_map, report)
                _migrate_fact_claims(aconn, db, chat_map, report)
                _migrate_episodes(aconn, db, chat_map, report)
            finally:
                aconn.close()

            if vectors_root.is_dir() and para_hashes:
                imported, dim = _import_memorix_vectors(db, vectors_root, para_hashes)
                report.vectors_imported = imported
                report.vector_dimension = dim

    report.elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return report


def _migrate_persons(
    aconn: sqlite3.Connection,
    db: HarnessDB,
    person_info_map: dict[str, dict[str, Any]],
    report: MigrationReport,
) -> None:
    now = time.time()
    tables = {r[0] for r in aconn.execute("SELECT name FROM sqlite_master WHERE type='table'")}

    snapshots: dict[str, sqlite3.Row] = {}
    if "person_profile_snapshots" in tables:
        for row in aconn.execute(
            """
            SELECT s.*
            FROM person_profile_snapshots s
            INNER JOIN (
                SELECT person_id, MAX(profile_version) AS max_ver
                FROM person_profile_snapshots
                GROUP BY person_id
            ) latest
            ON s.person_id = latest.person_id AND s.profile_version = latest.max_ver
            """
        ):
            snapshots[str(row["person_id"])] = row
        report.person_snapshots_migrated = len(snapshots)

    overrides: dict[str, str] = {}
    if "person_profile_overrides" in tables:
        for row in aconn.execute("SELECT person_id, override_text FROM person_profile_overrides"):
            pid = str(row["person_id"] or "").strip()
            if pid and row["override_text"]:
                overrides[pid] = str(row["override_text"])

    identities: dict[str, dict[str, Any]] = {}
    if "person_identities" in tables:
        for row in aconn.execute("SELECT * FROM person_identities"):
            pid = str(row["person_id"] or "").strip()
            if not pid:
                continue
            identities[pid] = {
                "person_id": pid,
                "platform": str(row["platform"] or "qq").strip() or "qq",
                "user_id": str(row["user_id"] or "").strip(),
                "canonical_name": str(row["canonical_name"] or "").strip(),
                "updated_at": float(row["updated_at"] or now),
            }

    for pid, pinfo in person_info_map.items():
        if pid not in identities:
            identities[pid] = {
                "person_id": pid,
                "platform": pinfo["platform"],
                "user_id": pinfo["user_id"],
                "canonical_name": pinfo["person_name"] or pinfo["user_nickname"] or pinfo["user_id"],
                "updated_at": now,
            }

    with db.transaction() as conn:
        for pid, ident in identities.items():
            pinfo = person_info_map.get(pid) or {}
            user_id = ident["user_id"] or pinfo.get("user_id") or ""
            platform = ident["platform"] or pinfo.get("platform") or "qq"
            canonical_name = (
                ident["canonical_name"]
                or pinfo.get("person_name")
                or pinfo.get("user_nickname")
                or user_id
            )
            group_cards = dict(pinfo.get("group_cards") or {})
            snap = snapshots.get(pid)
            profile_text = str(snap["profile_text"]) if snap is not None else ""
            profile_version = int(snap["profile_version"]) if snap is not None else 1
            updated_at = float(snap["updated_at"]) if snap is not None else float(ident["updated_at"])
            expires_at = float(snap["expires_at"]) if (snap is not None and snap["expires_at"] is not None) else None
            source_note = str(snap["source_note"] or "") if snap is not None else ""
            manual_override = overrides.get(pid, "")

            conn.execute(
                """
                INSERT INTO person_profiles (
                    person_id, platform, user_id, canonical_name, group_cards_json,
                    profile_text, manual_override, profile_version, updated_at,
                    expires_at, stale, source_note
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                ON CONFLICT(person_id) DO UPDATE SET
                    platform=excluded.platform,
                    user_id=CASE WHEN excluded.user_id != '' THEN excluded.user_id ELSE person_profiles.user_id END,
                    canonical_name=CASE WHEN excluded.canonical_name != '' THEN excluded.canonical_name ELSE person_profiles.canonical_name END,
                    group_cards_json=excluded.group_cards_json,
                    profile_text=CASE WHEN excluded.profile_text != '' THEN excluded.profile_text ELSE person_profiles.profile_text END,
                    manual_override=CASE WHEN excluded.manual_override != '' THEN excluded.manual_override ELSE person_profiles.manual_override END,
                    profile_version=MAX(person_profiles.profile_version, excluded.profile_version),
                    updated_at=MAX(person_profiles.updated_at, excluded.updated_at),
                    expires_at=excluded.expires_at,
                    source_note=excluded.source_note
                """,
                (
                    pid,
                    platform,
                    user_id,
                    canonical_name,
                    json.dumps(group_cards, ensure_ascii=False),
                    profile_text,
                    manual_override,
                    profile_version,
                    updated_at,
                    expires_at,
                    source_note,
                ),
            )
            report.person_profiles_migrated += 1
            if user_id:
                report.person_profiles_with_qq += 1

            for gid, card in group_cards.items():
                if card:
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO person_aliases (person_id, alias, group_id, first_seen, last_seen)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (pid, card, gid, updated_at, updated_at),
                    )
            if pinfo.get("user_nickname"):
                conn.execute(
                    """
                    INSERT OR IGNORE INTO person_aliases (person_id, alias, group_id, first_seen, last_seen)
                    VALUES (?, ?, '', ?, ?)
                    """,
                    (pid, pinfo["user_nickname"], updated_at, updated_at),
                )

        if "person_identity_aliases" in tables:
            for row in aconn.execute("SELECT person_id, alias, group_id, first_seen, last_seen FROM person_identity_aliases"):
                pid = str(row["person_id"] or "").strip()
                alias = str(row["alias"] or "").strip()
                if not pid or not alias:
                    continue
                gid = str(row["group_id"] or "").strip()
                first_seen = float(row["first_seen"] or now)
                last_seen = float(row["last_seen"] or now)
                conn.execute(
                    """
                    INSERT INTO person_aliases (person_id, alias, group_id, first_seen, last_seen)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(person_id, alias, group_id) DO UPDATE SET
                        first_seen=MIN(person_aliases.first_seen, excluded.first_seen),
                        last_seen=MAX(person_aliases.last_seen, excluded.last_seen)
                    """,
                    (pid, alias, gid, first_seen, last_seen),
                )
                report.person_aliases_migrated += 1


def _migrate_paragraphs(
    aconn: sqlite3.Connection,
    db: HarnessDB,
    chat_map: dict[str, str],
    report: MigrationReport,
) -> set[str]:
    now = time.time()
    tables = {r[0] for r in aconn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if "paragraphs" not in tables:
        return set()

    migrated_hashes: set[str] = set()
    rows = aconn.execute(
        """
        SELECT hash, content, created_at, updated_at, metadata, source,
               event_time_start, event_time_end, knowledge_type, is_permanent
        FROM paragraphs
        WHERE COALESCE(is_deleted, 0) = 0
        """
    ).fetchall()

    with db.transaction() as conn:
        for row in rows:
            phash = str(row["hash"] or "").strip()
            content = str(row["content"] or "").strip()
            if not phash or not content:
                continue
            migrated_hashes.add(phash)
            source = str(row["source"] or "").strip()
            created_at = float(row["created_at"] or now)
            updated_at = float(row["updated_at"] or created_at)
            valid_from = float(row["event_time_start"]) if row["event_time_start"] is not None else None
            valid_to = float(row["event_time_end"]) if row["event_time_end"] is not None else None
            meta_json = str(row["metadata"] or "{}")

            session_key = ""
            person_id = ""
            scope_type = "chat"
            scope_id = ""
            authority = "summary_derived"
            entry_type = "paragraph"

            if source.startswith("owner_explicit_memory:"):
                raw_cid = source.split(":", 1)[1]
                session_key = chat_map.get(raw_cid, f"legacy:{raw_cid}")
                scope_type = "chat"
                scope_id = session_key
                authority = "owner_pinned"
                entry_type = "owner_pinned"
                alias = _extract_pinned_alias(content)
                pinned_id = f"pin_{phash[:16]}"
                conn.execute(
                    """
                    INSERT INTO pinned_facts (
                        id, session_key, alias, content, authority,
                        created_by, source_msg_id, created_at, updated_at, is_active, source_hash
                    ) VALUES (?, ?, ?, ?, 'owner_pinned', 'migrated', '', ?, ?, 1, ?)
                    ON CONFLICT(source_hash) DO UPDATE SET
                        session_key=excluded.session_key,
                        alias=CASE WHEN excluded.alias != '' THEN excluded.alias ELSE pinned_facts.alias END,
                        content=excluded.content,
                        updated_at=MAX(pinned_facts.updated_at, excluded.updated_at)
                    """,
                    (pinned_id, session_key, alias, content, created_at, updated_at, phash),
                )
                report.pinned_facts_migrated += 1
            elif source.startswith("chat_summary:"):
                raw_cid = source.split(":", 1)[1]
                session_key = chat_map.get(raw_cid, f"legacy:{raw_cid}")
                scope_type = "chat"
                scope_id = session_key
            elif source.startswith("person_fact:"):
                person_id = source.split(":", 1)[1]
                scope_type = "person"
                scope_id = person_id
                try:
                    meta_obj = json.loads(meta_json)
                    cid = str(meta_obj.get("chat_id") or "")
                    if cid in chat_map:
                        session_key = chat_map[cid]
                except Exception:
                    pass
            else:
                session_key = _resolve_session_key_from_source(source, chat_map)
                scope_id = session_key or source

            entry_id = f"para:{phash}"
            conn.execute(
                """
                INSERT INTO memory_entries (
                    entry_id, entry_type, session_key, person_id, scope_type, scope_id,
                    fact_key, content, normalized_content, authority, stability, confidence,
                    valid_from, valid_to, created_at, updated_at, is_retracted,
                    source, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, '', ?, ?, ?, ?, 1.0, ?, ?, ?, ?, 0, ?, ?)
                ON CONFLICT(entry_id) DO UPDATE SET
                    session_key=excluded.session_key,
                    person_id=excluded.person_id,
                    content=excluded.content,
                    authority=excluded.authority,
                    updated_at=MAX(memory_entries.updated_at, excluded.updated_at)
                """,
                (
                    entry_id,
                    entry_type,
                    session_key,
                    person_id,
                    scope_type,
                    scope_id,
                    content,
                    content.lower(),
                    authority,
                    "permanent" if row["is_permanent"] else "stable",
                    valid_from,
                    valid_to,
                    created_at,
                    updated_at,
                    source,
                    meta_json,
                ),
            )
            conn.execute("DELETE FROM memory_fts WHERE entry_id = ?", (entry_id,))
            conn.execute(
                """
                INSERT INTO memory_fts (entry_id, session_key, person_id, authority, content, tokens)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (entry_id, session_key, person_id, authority, content, tokenize_for_fts(content)),
            )
            report.paragraphs_migrated += 1

    return migrated_hashes


def _migrate_fact_claims(
    aconn: sqlite3.Connection,
    db: HarnessDB,
    chat_map: dict[str, str],
    report: MigrationReport,
) -> None:
    now = time.time()
    tables = {r[0] for r in aconn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if "fact_claims" not in tables:
        return

    rows = aconn.execute(
        """
        SELECT claim_id, scope_type, scope_id, fact_key, value_text, value_normalized,
               stability, authority, confidence, valid_from, valid_to,
               created_at, updated_at, profile_section, polarity
        FROM fact_claims
        WHERE status = 'active'
        """
    ).fetchall()

    with db.transaction() as conn:
        for row in rows:
            cid = str(row["claim_id"] or "").strip()
            value_text = str(row["value_text"] or "").strip()
            if not cid or not value_text:
                continue
            scope_type = str(row["scope_type"] or "chat")
            raw_scope_id = str(row["scope_id"] or "")
            session_key = chat_map.get(raw_scope_id, f"legacy:{raw_scope_id}") if scope_type == "chat" else ""
            person_id = raw_scope_id if scope_type == "person" else ""
            authority = str(row["authority"] or "summary_derived")
            stability = str(row["stability"] or "stable")
            confidence = float(row["confidence"] if row["confidence"] is not None else 1.0)
            valid_from = float(row["valid_from"]) if row["valid_from"] is not None else None
            valid_to = float(row["valid_to"]) if row["valid_to"] is not None else None
            created_at = float(row["created_at"] or now)
            updated_at = float(row["updated_at"] or created_at)
            entry_id = f"claim:{cid}"
            meta = {
                "profile_section": str(row["profile_section"] or ""),
                "polarity": str(row["polarity"] or "positive"),
            }
            conn.execute(
                """
                INSERT INTO memory_entries (
                    entry_id, entry_type, session_key, person_id, scope_type, scope_id,
                    fact_key, content, normalized_content, authority, stability, confidence,
                    valid_from, valid_to, created_at, updated_at, is_retracted,
                    source, metadata_json
                ) VALUES (?, 'fact_claim', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 'a_memorix_fact_claim', ?)
                ON CONFLICT(entry_id) DO UPDATE SET
                    content=excluded.content,
                    confidence=excluded.confidence,
                    valid_from=excluded.valid_from,
                    valid_to=excluded.valid_to,
                    updated_at=MAX(memory_entries.updated_at, excluded.updated_at)
                """,
                (
                    entry_id,
                    session_key,
                    person_id,
                    scope_type,
                    session_key or person_id or raw_scope_id,
                    str(row["fact_key"] or ""),
                    value_text,
                    str(row["value_normalized"] or value_text.lower()),
                    authority,
                    stability,
                    confidence,
                    valid_from,
                    valid_to,
                    created_at,
                    updated_at,
                    json.dumps(meta, ensure_ascii=False),
                ),
            )
            conn.execute("DELETE FROM memory_fts WHERE entry_id = ?", (entry_id,))
            conn.execute(
                """
                INSERT INTO memory_fts (entry_id, session_key, person_id, authority, content, tokens)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (entry_id, session_key, person_id, authority, value_text, tokenize_for_fts(value_text)),
            )
            report.fact_claims_migrated += 1


def _migrate_episodes(
    aconn: sqlite3.Connection,
    db: HarnessDB,
    chat_map: dict[str, str],
    report: MigrationReport,
) -> None:
    now = time.time()
    tables = {r[0] for r in aconn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if "episodes" not in tables:
        return

    rows = aconn.execute(
        """
        SELECT episode_id, source, title, summary, event_time_start, event_time_end,
               participants_json, keywords_json, evidence_ids_json, llm_confidence,
               created_at, updated_at
        FROM episodes
        """
    ).fetchall()

    with db.transaction() as conn:
        for row in rows:
            eid = str(row["episode_id"] or "").strip()
            if not eid:
                continue
            source = str(row["source"] or "")
            session_key = _resolve_session_key_from_source(source, chat_map)
            conn.execute(
                """
                INSERT INTO episodes (
                    episode_id, session_key, source, title, summary,
                    event_time_start, event_time_end, participants_json,
                    keywords_json, evidence_ids_json, confidence, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(episode_id) DO UPDATE SET
                    session_key=excluded.session_key,
                    title=excluded.title,
                    summary=excluded.summary,
                    updated_at=MAX(episodes.updated_at, excluded.updated_at)
                """,
                (
                    eid,
                    session_key,
                    source,
                    str(row["title"] or ""),
                    str(row["summary"] or ""),
                    float(row["event_time_start"]) if row["event_time_start"] is not None else None,
                    float(row["event_time_end"]) if row["event_time_end"] is not None else None,
                    str(row["participants_json"] or "[]"),
                    str(row["keywords_json"] or "[]"),
                    str(row["evidence_ids_json"] or "[]"),
                    float(row["llm_confidence"] if row["llm_confidence"] is not None else 1.0),
                    float(row["created_at"] or now),
                    float(row["updated_at"] or now),
                ),
            )
            report.episodes_migrated += 1


def _migrate_emojis(
    mconn: sqlite3.Connection,
    emoji_store: EmojiStore,
    runtime_root: Path,
    report: MigrationReport,
) -> None:
    now = time.time()
    tables = {r[0] for r in mconn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if "images" not in tables:
        return
    rows = mconn.execute(
        """
        SELECT image_hash, description, full_path, query_count, is_registered,
               is_banned, no_file_flag, record_time, last_used_time
        FROM images
        WHERE UPPER(COALESCE(image_type, '')) = 'EMOJI'
          AND COALESCE(no_file_flag, 0) = 0
        """
    ).fetchall()

    for row in rows:
        report.emojis_scanned += 1
        rel_path = str(row["full_path"] or "").strip()
        if not rel_path:
            report.emojis_missing_file += 1
            continue
        p = Path(rel_path)
        if not p.is_absolute():
            p = (runtime_root / p).resolve()
        if not p.is_file():
            report.emojis_missing_file += 1
            continue
        try:
            data = p.read_bytes()
            res = emoji_store.ingest(
                data,
                description=str(row["description"] or ""),
                is_registered=bool(row["is_registered"]),
                is_banned=bool(row["is_banned"]),
                legacy_hash=str(row["image_hash"] or ""),
                usage_count=int(row["query_count"] or 0),
                created_at=_parse_timestamp(row["record_time"], now),
                last_used_at=(
                    _parse_timestamp(row["last_used_time"], now) if row["last_used_time"] is not None else None
                ),
            )
            if res.status == "created":
                report.emojis_created += 1
            else:
                report.emojis_deduped += 1
        except (OSError, EmojiContentError):
            report.emojis_invalid += 1
