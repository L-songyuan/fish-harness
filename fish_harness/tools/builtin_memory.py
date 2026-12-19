"""Memory & tool-result tools: memory_search, memory_upsert, memory_retract, person_profile_get, read_tool_result."""

from __future__ import annotations

import json
from typing import Any

from fish_harness.store.memory import MemoryEngine
from fish_harness.store.tool_results import ToolResultStore
from fish_harness.types import LLMToolSpec, ToolContext, ToolExecutionResult

from .registry import ToolRegistry


def register_memory_tools(
    registry: ToolRegistry,
    *,
    memory_engine: MemoryEngine,
    tool_result_store: ToolResultStore,
) -> None:
    """Register the 5 memory & paged-result tools on the static ToolRegistry."""

    # 1. memory_search (read_only=True)
    async def handle_memory_search(args: dict[str, Any], ctx: ToolContext) -> ToolExecutionResult:
        query = str(args.get("query") or "").strip()
        if not query:
            return ToolExecutionResult(
                tool_call_id="",
                name="memory_search",
                output=json.dumps({"ok": False, "error": "empty_query"}, ensure_ascii=False),
                is_error=True,
            )
        person_id = str(args.get("person_id") or "").strip() or None
        limit = max(1, min(20, int(args.get("limit") or 8)))
        include_episodes = bool(args.get("include_episodes", True))

        # A model-supplied scope (including legacy "all") cannot widen host access.
        hits = await memory_engine.search_async(
            query,
            session_key=ctx.session_key,
            person_id=person_id,
            limit=limit,
            include_episodes=include_episodes,
        )
        return ToolExecutionResult(
            tool_call_id="",
            name="memory_search",
            output=json.dumps(
                {
                    "ok": True,
                    "query": query,
                    "scope": "session",
                    "count": len(hits),
                    "results": hits,
                },
                ensure_ascii=False,
            ),
            is_error=False,
        )

    registry.register(
        LLMToolSpec(
            name="memory_search",
            description=(
                "检索长期记忆（精确置顶约定 + FTS5关键词 + 可选语义向量 + 历史事件片段）。"
                "遇到群内简称/别称或往事核实时请按原文关键词优先检索。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "检索关键词或简称原文"},
                    "scope": {
                        "type": "string",
                        "enum": ["session", "all"],
                        "description": "仅检索当前会话（兼容旧参数 all，范围同 session）",
                    },
                    "person_id": {"type": "string", "description": "可选：按特定人物ID过滤"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 20, "description": "最多返回条数（默认8）"},
                    "include_episodes": {"type": "boolean", "description": "是否包含历史事件摘要（默认true）"},
                },
                "required": ["query"],
            },
            read_only=True,
            is_terminal=False,
        ),
        handle_memory_search,
    )

    # 2. memory_upsert (read_only=False; C4 host-enforced owner ACL!)
    async def handle_memory_upsert(args: dict[str, Any], ctx: ToolContext) -> ToolExecutionResult:
        content = str(args.get("content") or "").strip()
        if not content:
            return ToolExecutionResult(
                tool_call_id="",
                name="memory_upsert",
                output=json.dumps({"ok": False, "error": "empty_content"}, ensure_ascii=False),
                is_error=True,
            )
        kind = str(args.get("kind") or "owner_pinned").strip().lower()
        alias = str(args.get("alias") or "").strip()
        person_id = str(args.get("person_id") or "").strip()
        stability = str(args.get("stability") or "stable").strip().lower()

        if kind == "owner_pinned":
            res = memory_engine.upsert_owner_pinned(ctx, content, alias=alias)
            return ToolExecutionResult(
                tool_call_id="",
                name="memory_upsert",
                output=json.dumps(res, ensure_ascii=False),
                is_error=not bool(res.get("ok")),
                payload=res,
            )

        has_human = any(ev.sender_role in ("owner", "human") for ev in ctx.inbound_batch)
        authority = "direct_user" if has_human else "unverified_chatter"
        res = await memory_engine.upsert_fact_async(
            content=content,
            session_key=ctx.session_key,
            person_id=person_id,
            scope_type="person" if person_id else "chat",
            fact_key=alias,
            authority=authority,
            stability=stability if stability in ("permanent", "stable", "temporary") else "stable",
            source="tool_memory_upsert",
            lane="background",
        )
        return ToolExecutionResult(
            tool_call_id="",
            name="memory_upsert",
            output=json.dumps(res, ensure_ascii=False),
            is_error=False,
            payload=res,
        )

    registry.register(
        LLMToolSpec(
            name="memory_upsert",
            description=(
                "写入长期记忆。kind='owner_pinned' 受宿主主人权限严格校验（群聊需主人真实@我，私聊无需@），"
                "落盘并读回校验成功后返回 ok=true 与 verified_readback=true。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "content": {"type": "string", "description": "要记住的完整事实或约定内容"},
                    "kind": {
                        "type": "string",
                        "enum": ["owner_pinned", "fact"],
                        "description": "owner_pinned=主人置顶约定（默认，严格ACL校验）；fact=普通会话事实",
                    },
                    "alias": {"type": "string", "description": "可选：精确触发简称/别称（如群内常用简称或代号）"},
                    "person_id": {"type": "string", "description": "可选：关联人物ID"},
                    "stability": {"type": "string", "enum": ["permanent", "stable", "temporary"]},
                },
                "required": ["content"],
            },
            read_only=False,
            is_terminal=False,
        ),
        handle_memory_upsert,
    )

    # 3. memory_retract (read_only=False)
    async def handle_memory_retract(args: dict[str, Any], ctx: ToolContext) -> ToolExecutionResult:
        entry_id = str(args.get("entry_id") or "").strip()
        reason = str(args.get("reason") or "retracted_by_request").strip()
        if not entry_id:
            return ToolExecutionResult(
                tool_call_id="",
                name="memory_retract",
                output=json.dumps({"ok": False, "error": "missing_entry_id"}, ensure_ascii=False),
                is_error=True,
            )

        is_pinned_target = entry_id.startswith("pin_") or entry_id.startswith("pin_entry:")
        if not is_pinned_target:
            row = memory_engine.db.connect().execute(
                "SELECT authority FROM memory_entries WHERE entry_id = ? AND session_key = ?",
                (entry_id, ctx.session_key.canonical),
            ).fetchone()
            if row is not None and str(row["authority"]) == "owner_pinned":
                is_pinned_target = True

        if is_pinned_target:
            allowed, acl_reason, _ = memory_engine.verify_owner_memory_acl(ctx)
            if not allowed:
                return ToolExecutionResult(
                    tool_call_id="",
                    name="memory_retract",
                    output=json.dumps(
                        {"ok": False, "error": "owner_acl_denied", "reason": acl_reason},
                        ensure_ascii=False,
                    ),
                    is_error=True,
                )

        removed = memory_engine.retract_entry(entry_id, reason=reason, session_key=ctx.session_key)
        return ToolExecutionResult(
            tool_call_id="",
            name="memory_retract",
            output=json.dumps(
                {"ok": removed, "entry_id": entry_id, "retracted": removed},
                ensure_ascii=False,
            ),
            is_error=not removed,
        )

    registry.register(
        LLMToolSpec(
            name="memory_retract",
            description="撤回/作废一条过期或错误的记忆（撤回主人置顶记忆同样需要宿主主人权限验证）。",
            parameters={
                "type": "object",
                "properties": {
                    "entry_id": {"type": "string", "description": "要撤回的记忆ID或置顶ID"},
                    "reason": {"type": "string", "description": "撤回原因"},
                },
                "required": ["entry_id"],
            },
            read_only=False,
            is_terminal=False,
        ),
        handle_memory_retract,
    )

    # 4. person_profile_get (read_only=True, C5 1.5s non-blocking cap)
    async def handle_person_profile_get(args: dict[str, Any], ctx: ToolContext) -> ToolExecutionResult:
        ident = str(args.get("user_id_or_name") or "").strip()
        if not ident:
            return ToolExecutionResult(
                tool_call_id="",
                name="person_profile_get",
                output=json.dumps({"ok": False, "error": "missing_identifier"}, ensure_ascii=False),
                is_error=True,
            )
        profile = await memory_engine.get_person_profile_fast(ident, session_key=ctx.session_key, timeout_s=1.5)
        if profile is None:
            return ToolExecutionResult(
                tool_call_id="",
                name="person_profile_get",
                output=json.dumps({"ok": False, "found": False, "identifier": ident}, ensure_ascii=False),
                is_error=False,
            )
        return ToolExecutionResult(
            tool_call_id="",
            name="person_profile_get",
            output=json.dumps({"ok": True, "found": True, "profile": profile}, ensure_ascii=False),
            is_error=False,
        )

    registry.register(
        LLMToolSpec(
            name="person_profile_get",
            description="快速非阻塞查询某位群友/主人的已缓存人物画像与历史别名（<=1.5秒，绝不阻塞主流程）。",
            parameters={
                "type": "object",
                "properties": {
                    "user_id_or_name": {"type": "string", "description": "QQ号、昵称、群名片或person_id"},
                },
                "required": ["user_id_or_name"],
            },
            read_only=True,
            is_terminal=False,
        ),
        handle_person_profile_get,
    )

    # 5. read_tool_result (read_only=True)
    async def handle_read_tool_result(args: dict[str, Any], ctx: ToolContext) -> ToolExecutionResult:
        result_id = str(args.get("result_id") or "").strip()
        if not result_id:
            return ToolExecutionResult(
                tool_call_id="",
                name="read_tool_result",
                output=json.dumps({"ok": False, "error": "missing_result_id"}, ensure_ascii=False),
                is_error=True,
            )
        offset = int(args.get("offset") or 0)
        limit = int(args.get("limit") or 2500)
        keyword = str(args.get("keyword") or "")
        data = tool_result_store.read(
            result_id, offset=offset, limit=limit, keyword=keyword, session_key=ctx.session_key.canonical
        )
        return ToolExecutionResult(
            tool_call_id="",
            name="read_tool_result",
            output=json.dumps(data, ensure_ascii=False),
            is_error=not bool(data.get("ok")),
        )

    registry.register(
        LLMToolSpec(
            name="read_tool_result",
            description="分页读取或按关键词检索此前因过长而被截断落盘的工具输出结果。",
            parameters={
                "type": "object",
                "properties": {
                    "result_id": {"type": "string", "description": "截断提示中返回的 result_id"},
                    "offset": {"type": "integer", "minimum": 0, "description": "起始字符偏移（默认0）"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 8000, "description": "本次读取字符数（默认2500）"},
                    "keyword": {"type": "string", "description": "可选：在完整输出中搜索关键词片段"},
                },
                "required": ["result_id"],
            },
            read_only=True,
            is_terminal=False,
        ),
        handle_read_tool_result,
    )
