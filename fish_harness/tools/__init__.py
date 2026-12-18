"""Unified static tool registry and builtin tools for FishHarness."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from fish_harness.config import HarnessConfig
from fish_harness.store.db import HarnessDB
from fish_harness.store.emoji_store import EmojiStore
from fish_harness.store.memory import MemoryEngine
from fish_harness.store.scheduler import ScheduledTaskStore
from fish_harness.store.tool_results import ToolResultStore

from .builtin_actions import (
    VoiceSynthesisError,
    VoiceSynthesizerFn,
    register_action_tools,
    synthesize_mimo_wav,
    synthesize_openai_speech,
    validate_pcm_wav,
    validate_tts_text,
)
from .builtin_media import (
    ImageGenerationError,
    ImageGeneratorFn,
    SendImageFn,
    generate_openai_compatible_image,
    register_media_tools,
    verify_drawing_batch_proof,
)
from .builtin_memory import register_memory_tools
from .builtin_scheduler import register_scheduler_tools
from .browser_bridge import (
    EDGE_BROWSER_USER_AGENT,
    LocalBrowserBridge,
    MAX_RENDER_SUBRESOURCES,
    find_local_browser_executable,
    unwrap_bing_url,
)
from .builtin_web import (
    FetchBackendFn,
    PerHostLimiter,
    SSRFBlockedError,
    SearchBackendError,
    SearchBackendFn,
    download_public_bytes,
    extract_readable_html,
    fetch_public_url,
    parse_duckduckgo_html,
    parse_exa_mcp_text,
    parse_so360_html,
    parse_yahoo_html,
    register_web_tools,
    resolve_and_validate_host,
    search_duckduckgo_html,
    search_exa,
    search_exa_mcp,
    search_searxng,
    search_so360_html,
    search_tavily,
    search_yahoo_html,
    validate_public_url,
)
from .registry import RegisteredTool, ToolHandler, ToolRegistry
from .subagent import SUBAGENT_ALLOWED_TOOLS, ChatProviderProtocol, register_subagent_tool


def build_default_tool_registry(
    *,
    config: HarnessConfig,
    db: HarnessDB,
    memory_engine: MemoryEngine,
    emoji_store: EmojiStore,
    tool_result_store: ToolResultStore,
    provider: ChatProviderProtocol | None = None,
    voice_synthesizer: VoiceSynthesizerFn | None = None,
    image_generator: ImageGeneratorFn | None = None,
    send_image_fn: SendImageFn | None = None,
    search_backends: dict[str, SearchBackendFn] | None = None,
    fetch_backend: FetchBackendFn | None = None,
    browser_bridge: LocalBrowserBridge | None = None,
    media_cache_dir: Path | None = None,
    allow_group_humans_draw: bool | None = None,
    scheduler: Any | None = None,
    scheduler_provider_key: str = "image_gen",
    scheduler_store: ScheduledTaskStore | None = None,
    on_tasks_changed: Callable[[], None] | None = None,
    telemetry: Any | None = None,
    freeze: bool = True,
) -> ToolRegistry:
    """Build and freeze the static FishHarness ToolRegistry in deterministic order."""
    registry = ToolRegistry(tool_result_store=tool_result_store, telemetry=telemetry)

    # 1. Terminal actions
    register_action_tools(
        registry,
        config=config,
        emoji_store=emoji_store,
        voice_synthesizer=voice_synthesizer,
        media_cache_dir=media_cache_dir,
        telemetry=telemetry,
    )
    # 2. Memory & paged tool result inspection
    register_memory_tools(
        registry,
        memory_engine=memory_engine,
        tool_result_store=tool_result_store,
    )
    # 3. Visual & image generation
    register_media_tools(
        registry,
        config=config,
        db=db,
        emoji_store=emoji_store,
        media_cache_dir=media_cache_dir,
        image_generator=image_generator,
        send_image_fn=send_image_fn,
        allow_group_humans_draw=allow_group_humans_draw,
        scheduler=scheduler,
        scheduler_provider_key=scheduler_provider_key,
    )
    # 4. Parallel web search & fetch
    register_web_tools(
        registry,
        config=config,
        search_backends=search_backends,
        fetch_backend=fetch_backend,
        browser_bridge=browser_bridge,
    )
    # 5. Persistent scheduled tasks & reminders (registered statically when scheduler_store is supplied)
    if scheduler_store is not None:
        register_scheduler_tools(
            registry,
            config=config,
            scheduler_store=scheduler_store,
            on_tasks_changed=on_tasks_changed,
        )
    # 6. Isolated read-only high/max-effort subagent (registered LAST so it captures all read-only tools)
    register_subagent_tool(
        registry,
        config=config,
        provider=provider,
    )

    if freeze:
        registry.freeze()
    return registry


__all__ = [
    "ChatProviderProtocol",
    "EDGE_BROWSER_USER_AGENT",
    "FetchBackendFn",
    "ImageGenerationError",
    "ImageGeneratorFn",
    "LocalBrowserBridge",
    "MAX_RENDER_SUBRESOURCES",
    "PerHostLimiter",
    "RegisteredTool",
    "SSRFBlockedError",
    "SUBAGENT_ALLOWED_TOOLS",
    "SearchBackendError",
    "SearchBackendFn",
    "SendImageFn",
    "ToolHandler",
    "ToolRegistry",
    "VoiceSynthesisError",
    "VoiceSynthesizerFn",
    "build_default_tool_registry",
    "download_public_bytes",
    "extract_readable_html",
    "fetch_public_url",
    "find_local_browser_executable",
    "generate_openai_compatible_image",
    "parse_duckduckgo_html",
    "parse_exa_mcp_text",
    "parse_so360_html",
    "parse_yahoo_html",
    "register_action_tools",
    "register_media_tools",
    "register_memory_tools",
    "register_scheduler_tools",
    "register_subagent_tool",
    "register_web_tools",
    "resolve_and_validate_host",
    "search_duckduckgo_html",
    "search_exa",
    "search_exa_mcp",
    "search_searxng",
    "search_so360_html",
    "search_tavily",
    "search_yahoo_html",
    "synthesize_mimo_wav",
    "synthesize_openai_speech",
    "unwrap_bing_url",
    "validate_pcm_wav",
    "validate_public_url",
    "validate_tts_text",
    "verify_drawing_batch_proof",
]
