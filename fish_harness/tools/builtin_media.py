"""Visual & media tools: show_emoji_list, crop_zoom, and OpenAI-compatible generate_image."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
import re
import uuid
from pathlib import Path
from typing import Any, Awaitable, Callable

import httpx
from PIL import Image, ImageOps

from fish_harness.config import HarnessConfig
from fish_harness.onebot.media import MAX_STATIC_SOURCE_PIXELS
from fish_harness.store.db import HarnessDB
from fish_harness.store.emoji_store import EmojiStore, MAX_SOURCE_PIXELS
from fish_harness.types import (
    InboundEvent,
    LLMToolSpec,
    MediaAttachment,
    ToolContext,
    ToolExecutionResult,
)

from .builtin_web import SSRFBlockedError, download_public_bytes
from .registry import ToolRegistry


DEFAULT_IMAGE_GEN_BASE_URL = "https://api.openai.com/v1"
DEFAULT_IMAGE_GEN_ENDPOINT_PATH = "/images/generations"
DEFAULT_IMAGE_GEN_MODEL = "gpt-image-1"
DEFAULT_IMAGE_GEN_SIZE = "1024x1024"
IMAGE_MAX_PROMPT = 1000
IMAGE_MAX_BYTES = 10 * 1024 * 1024
IMAGE_TIMEOUT_SECONDS = 90.0

_DRAW_INTENT_RE = re.compile(
    r"(画|绘|生图|出图|配图|插画|立绘|头像|壁纸|海报|草图|涂鸦|漫画|二次元图|来张|整一张|生成.*图|draw|paint|sketch|illustrat|generate.*image|picture)",
    re.IGNORECASE,
)


class ImageGenerationError(ValueError):
    """Safe static error code for image generation failures."""


ImageGeneratorFn = Callable[[str], Awaitable[bytes]]
SendImageFn = Callable[[ToolContext, Path, str | None], Awaitable[dict[str, Any]]]
UrlDownloaderFn = Callable[[str], Awaitable[bytes]]


def _strip_png_metadata(raw_bytes: bytes) -> bytes:
    old_limit = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = MAX_SOURCE_PIXELS
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            rgb = img.convert("RGB")
            out = io.BytesIO()
            rgb.save(out, format="PNG")
            return out.getvalue()
    except Exception:
        raise ImageGenerationError("invalid_image") from None
    finally:
        Image.MAX_IMAGE_PIXELS = old_limit


def _build_image_endpoint(base_url: str, endpoint_path: str) -> str:
    path = str(endpoint_path or DEFAULT_IMAGE_GEN_ENDPOINT_PATH).strip()
    if path.lower().startswith(("http://", "https://")):
        return path
    base = str(base_url or DEFAULT_IMAGE_GEN_BASE_URL).strip().rstrip("/")
    if not base.lower().startswith(("http://", "https://")):
        raise ImageGenerationError("invalid_endpoint")
    if not path.startswith("/"):
        path = "/" + path
    return base + path


async def generate_openai_compatible_image(
    prompt: str,
    *,
    api_key: str,
    base_url: str = DEFAULT_IMAGE_GEN_BASE_URL,
    endpoint_path: str = DEFAULT_IMAGE_GEN_ENDPOINT_PATH,
    model: str = DEFAULT_IMAGE_GEN_MODEL,
    size: str = DEFAULT_IMAGE_GEN_SIZE,
    response_format: str = "",
    max_prompt_chars: int = IMAGE_MAX_PROMPT,
    timeout_s: float = IMAGE_TIMEOUT_SECONDS,
    bypass_proxy: bool = False,
    transport: httpx.AsyncBaseTransport | None = None,
    url_downloader: UrlDownloaderFn | None = None,
) -> bytes:
    """Call an OpenAI-compatible ``/images/generations`` endpoint and return clean PNG bytes.

    Handles both inline ``b64_json`` responses and remote ``url`` responses (downloaded
    via SSRF-validated, DNS-pinned fetch without forwarding provider API keys).
    """
    effective_max_prompt = max(1, int(max_prompt_chars or IMAGE_MAX_PROMPT))
    clean_prompt = " ".join(str(prompt or "").split()).strip()
    if not clean_prompt or len(clean_prompt) > effective_max_prompt:
        raise ImageGenerationError("invalid_prompt")
    if not api_key or any(ord(c) < 32 or ord(c) > 126 for c in api_key):
        raise ImageGenerationError("credentials_unavailable")

    endpoint = _build_image_endpoint(base_url, endpoint_path)
    payload: dict[str, Any] = {
        "model": str(model or DEFAULT_IMAGE_GEN_MODEL).strip(),
        "prompt": clean_prompt,
        "size": str(size or DEFAULT_IMAGE_GEN_SIZE).strip(),
        "n": 1,
    }
    clean_resp_fmt = str(response_format or "").strip()
    if clean_resp_fmt:
        payload["response_format"] = clean_resp_fmt
    try:
        async with asyncio.timeout(max(5.0, float(timeout_s))):
            async with httpx.AsyncClient(
                transport=transport,
                timeout=httpx.Timeout(max(10.0, float(timeout_s)), connect=10.0),
                follow_redirects=False,
                trust_env=not bypass_proxy,
            ) as client:
                resp = await client.post(
                    endpoint,
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                )
                if resp.status_code in (401, 403):
                    raise ImageGenerationError("credentials_rejected")
                if resp.status_code == 429:
                    raise ImageGenerationError("rate_limited")
                if resp.status_code != 200:
                    raise ImageGenerationError("provider_rejected")
                body = resp.json()
                data = body.get("data")
                if not isinstance(data, list) or not data or not isinstance(data[0], dict):
                    raise ImageGenerationError("provider_rejected")
                first = data[0]

                if isinstance(first.get("b64_json"), str) and first["b64_json"].strip():
                    raw = base64.b64decode(first["b64_json"].strip(), validate=True)
                    if len(raw) > IMAGE_MAX_BYTES:
                        raise ImageGenerationError("image_too_large")
                    return await asyncio.to_thread(_strip_png_metadata, raw)

                image_url = str(first.get("url") or "").strip()
                if not image_url:
                    raise ImageGenerationError("provider_rejected")

            # Download remote image URL using SSRF-safe downloader (never sending provider api_key!).
            if url_downloader is not None:
                raw_bytes = await url_downloader(image_url)
            else:
                try:
                    raw_bytes = await download_public_bytes(
                        image_url,
                        max_bytes=IMAGE_MAX_BYTES,
                        timeout_s=min(45.0, float(timeout_s)),
                        transport=transport,
                    )
                except SSRFBlockedError:
                    raise ImageGenerationError("untrusted_image_url") from None
                except ValueError as exc:
                    if str(exc) == "response_too_large":
                        raise ImageGenerationError("image_too_large") from None
                    raise ImageGenerationError("image_download_failed") from None
                except Exception:
                    raise ImageGenerationError("image_download_failed") from None

            if len(raw_bytes) > IMAGE_MAX_BYTES:
                raise ImageGenerationError("image_too_large")
            return await asyncio.to_thread(_strip_png_metadata, raw_bytes)
    except ImageGenerationError:
        raise
    except (TimeoutError, httpx.TimeoutException):
        raise ImageGenerationError("generation_timeout") from None
    except Exception:
        raise ImageGenerationError("generation_failed") from None


def verify_drawing_batch_proof(
    ctx: ToolContext,
    *,
    reference_msg_id: str | None = None,
    allow_group_humans: bool = False,
) -> tuple[bool, str, InboundEvent | None]:
    """Enforce C8 Host Inbound-Batch Proof & Owner/Group ACL for generate_image.

    - Never trusts model arguments for sender identity or group membership.
    - Rejects peer-bot messages unconditionally.
    - Requires an authentic current-turn authorized inbound event with genuine drawing intent.
    - In groups, requires authentic first-level ``mentions_bot == True`` on the triggering message.
    """
    if not ctx.inbound_batch:
        return False, "no_inbound_event_in_turn", None
    if reference_msg_id and ctx.is_peer_bot_msg(reference_msg_id):
        return False, "peer_bot_reference_forbidden", None

    owner_qq = str(ctx.owner_qq or "").strip()
    ref_in_batch = bool(reference_msg_id and any(ev.msg_id == reference_msg_id for ev in ctx.inbound_batch))
    candidates: list[InboundEvent] = []
    for ev in ctx.inbound_batch:
        if ev.sender_role == "peer_bot" or ctx.is_peer_bot_user(ev.sender_id):
            continue
        is_owner = bool(owner_qq) and str(ev.sender_id).strip() == owner_qq and ev.sender_role == "owner"
        if not is_owner and not (allow_group_humans and ev.sender_role == "human"):
            continue
        if ctx.session_key.is_private and str(ev.sender_id).strip() != ctx.session_key.chat_id:
            continue
        if ctx.session_key.is_group and not ev.mentions_bot:
            continue
        if reference_msg_id and ev.msg_id != reference_msg_id:
            continue
        candidates.append(ev)

    if not candidates:
        if reference_msg_id and not ref_in_batch:
            return False, "reference_msg_not_authorized_in_current_batch", None
        return False, "drawing_acl_denied_owner_or_at_bot_required", None

    for ev in reversed(candidates):
        combined_text = ev.text or ""
        if ev.quote and ev.quote.voice_transcript:
            combined_text += " " + ev.quote.voice_transcript
        for att in ev.attachments:
            if att.transcript:
                combined_text += " " + att.transcript
        if _DRAW_INTENT_RE.search(combined_text):
            return True, "ok", ev

    return False, "no_drawing_request_in_inbound_batch", None


def _extract_attachment_bytes(att: MediaAttachment) -> bytes | None:
    """Read attachment bytes, ALWAYS preferring lossless original `extra['storage_path']` first."""
    extra = att.extra if isinstance(att.extra, dict) else {}
    storage_path = str(extra.get("storage_path") or "").strip()
    if storage_path:
        sp = Path(storage_path)
        try:
            if sp.is_file():
                return sp.read_bytes()
        except OSError:
            pass
    if att.local_path:
        lp = Path(att.local_path)
        try:
            if lp.is_file():
                return lp.read_bytes()
        except OSError:
            pass
    if att.data_b64:
        raw_b64 = att.data_b64.split(",", 1)[1] if att.data_b64.startswith("data:") else att.data_b64
        return base64.b64decode(raw_b64)
    return None


def _resolve_media_attachment_bytes(
    media_id: str,
    ctx: ToolContext,
    media_cache_dir: Path,
) -> bytes | None:
    target = str(media_id or "").strip()
    if not target:
        return None

    candidates: list[MediaAttachment] = []
    # 1. Search current-turn inbound_batch first (newest first).
    for ev in reversed(ctx.inbound_batch):
        for att in reversed(ev.attachments):
            candidates.append(att)

    # 2. Then search recent historical turns (already ordered newest first by AgentLoop).
    recent_raw = ctx.extra.get("recent_media_attachments") or []
    for item in recent_raw:
        if isinstance(item, MediaAttachment):
            candidates.append(item)
        elif isinstance(item, dict):
            try:
                candidates.append(MediaAttachment.model_validate(item))
            except Exception:
                continue

    for att in candidates:
        extra = att.extra if isinstance(att.extra, dict) else {}
        source_id = str(extra.get("source_media_id") or "").strip()
        if att.media_id == target or (source_id and source_id == target):
            raw = _extract_attachment_bytes(att)
            if raw:
                return raw

    # 3. Fallback lookup in media cache directory by safe basename stem.
    safe_stem = re.sub(r"[^A-Za-z0-9._-]", "", target)
    if safe_stem and media_cache_dir.is_dir():
        for ext in ("", ".png", ".jpg", ".jpeg", ".webp", ".gif"):
            cand = media_cache_dir / f"{safe_stem}{ext}"
            if cand.is_file():
                return cand.read_bytes()
    return None


def register_media_tools(
    registry: ToolRegistry,
    *,
    config: HarnessConfig,
    db: HarnessDB,
    emoji_store: EmojiStore,
    media_cache_dir: Path | None = None,
    image_generator: ImageGeneratorFn | None = None,
    send_image_fn: SendImageFn | None = None,
    allow_group_humans_draw: bool | None = None,
    scheduler: Any | None = None,
    scheduler_provider_key: str = "image_gen",
) -> None:
    """Register visual & media tools: show_emoji_list, crop_zoom, generate_image."""
    cache_dir = Path(media_cache_dir or config.media_cache_dir)
    effective_allow_humans = (
        bool(allow_group_humans_draw)
        if allow_group_humans_draw is not None
        else bool(config.image_gen.allow_group_humans)
    )

    # 1. show_emoji_list (read_only=True -> returns collage PNG directly to multimodal vision)
    async def handle_show_emoji_list(args: dict[str, Any], ctx: ToolContext) -> ToolExecutionResult:
        query = str(args.get("query") or "").strip()
        page = max(1, int(args.get("page") or 1))
        page_size = max(1, min(25, int(args.get("page_size") or 25)))
        registered_only = bool(args.get("registered_only", True))

        collage = await asyncio.to_thread(
            emoji_store.render_emoji_catalog_collage,
            query=query,
            registered_only=registered_only,
            page=page,
            page_size=page_size,
        )
        if not collage["items"] and registered_only:
            collage = await asyncio.to_thread(
                emoji_store.render_emoji_catalog_collage,
                query=query,
                registered_only=False,
                page=page,
                page_size=page_size,
            )
        # If filtered query still returned 0 total hits, fall back to browsing top emojis cleanly.
        fallback_unfiltered = False
        if not collage["items"] and query and int(collage.get("total") or 0) == 0:
            fb_collage = await asyncio.to_thread(
                emoji_store.render_emoji_catalog_collage,
                query="",
                registered_only=registered_only,
                page=1,
                page_size=page_size,
            )
            if not fb_collage["items"] and registered_only:
                fb_collage = await asyncio.to_thread(
                    emoji_store.render_emoji_catalog_collage,
                    query="",
                    registered_only=False,
                    page=1,
                    page_size=page_size,
                )
            if fb_collage["items"]:
                collage = fb_collage
                fallback_unfiltered = True

        compact_items = [
            {
                "index": idx + 1,
                "emoji_id": item["emoji_id"],
                "description": item["description"],
                "tags": item["tags"][:5],
                "is_animated": item["is_animated"],
                "is_registered": item["is_registered"],
                "usage_count": item["usage_count"],
            }
            for idx, item in enumerate(collage["items"])
        ]
        shown_ids = ctx.extra.setdefault("shown_emoji_ids", set())
        valid_emoji_ids: list[str] = []
        for item in compact_items:
            full_hash = str(item["emoji_id"]).strip()
            if not full_hash:
                continue
            short_id = full_hash[:8]
            if short_id not in valid_emoji_ids:
                valid_emoji_ids.append(short_id)
            if isinstance(shown_ids, set):
                shown_ids.add(full_hash)
                shown_ids.add(short_id)
            elif isinstance(shown_ids, list):
                if full_hash not in shown_ids:
                    shown_ids.append(full_hash)
                if short_id not in shown_ids:
                    shown_ids.append(short_id)

        attachments: list[MediaAttachment] = []
        if collage.get("image_b64"):
            attachments.append(
                MediaAttachment(
                    media_id=f"emoji_collage_p{collage['page']}",
                    kind="image",
                    mime_type="image/png",
                    data_b64=collage["image_b64"],
                    width=collage["width"],
                    height=collage["height"],
                    caption=f"表情包网格图第{collage['page']}页（共{len(compact_items)}张）",
                )
            )
        result_payload: dict[str, Any] = {
            "ok": True,
            "query": query,
            "page": collage["page"],
            "total": collage["total"],
            "total_pages": collage["total_pages"],
            "has_collage_image": bool(attachments),
            "valid_emoji_ids": valid_emoji_ids,
            "contract": "send_emoji 的 emoji_id 必须严格从 valid_emoji_ids（8位十六进制）中选取，禁止编造中文描述",
            "items": compact_items,
        }
        if fallback_unfiltered:
            result_payload["fallback_unfiltered"] = True
            result_payload["note"] = (
                f"未找到与 '{query}' 匹配的表情包，已自动返回热门可用表情列表。"
                "请从 items 中挑选合适的 emoji_id 调用 send_emoji（切勿把描述文字当作 emoji_id），或改用单个关键词重试。"
            )
        elif not compact_items:
            result_payload["note"] = "当前表情包库暂无可用条目，可改用其他关键词/留空 query 重试，或直接用 emit_reply 回复。"
        return ToolExecutionResult(
            tool_call_id="",
            name="show_emoji_list",
            output=json.dumps(result_payload, ensure_ascii=False),
            is_error=False,
            image_attachments=attachments,
        )

    registry.register(
        LLMToolSpec(
            name="show_emoji_list",
            description="查看表情包库目录并返回带编号的拼图网格，供你从 items 中挑选精确的 emoji_id 后调用 send_emoji。",
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "可选：按情绪或标签关键词筛选（建议单个词或空格分隔，如 '开心'、'无语'、'猫猫'；留空浏览热门全部）",
                    },
                    "page": {"type": "integer", "minimum": 1, "description": "页码（默认1）"},
                    "page_size": {"type": "integer", "minimum": 1, "maximum": 25, "description": "每页返回数量（1~25，默认25）"},
                    "registered_only": {"type": "boolean", "description": "是否仅显示已审核注册的表情（默认true）"},
                },
            },
            read_only=True,
            is_terminal=False,
        ),
        handle_show_emoji_list,
    )

    # 2. crop_zoom (read_only=True)
    async def handle_crop_zoom(args: dict[str, Any], ctx: ToolContext) -> ToolExecutionResult:
        media_id = str(args.get("media_id") or "").strip()
        raw_bytes = _resolve_media_attachment_bytes(media_id, ctx, cache_dir)
        if not raw_bytes:
            return ToolExecutionResult(
                tool_call_id="",
                name="crop_zoom",
                output=json.dumps({"ok": False, "error": f"media_not_found:{media_id}"}, ensure_ascii=False),
                is_error=True,
            )

        try:
            x = float(args["x"])
            y = float(args["y"])
            w = float(args["width"])
            h = float(args["height"])
        except (KeyError, TypeError, ValueError):
            return ToolExecutionResult(
                tool_call_id="",
                name="crop_zoom",
                output=json.dumps({"ok": False, "error": "invalid_crop_coordinates"}, ensure_ascii=False),
                is_error=True,
            )

        def _do_crop() -> tuple[str, int, int, int, int, tuple[int, int, int, int]]:
            old_limit = Image.MAX_IMAGE_PIXELS
            Image.MAX_IMAGE_PIXELS = MAX_STATIC_SOURCE_PIXELS
            try:
                with Image.open(io.BytesIO(raw_bytes)) as opened:
                    raw_w, raw_h = opened.size
                    if raw_w <= 0 or raw_h <= 0 or raw_w * raw_h > MAX_STATIC_SOURCE_PIXELS:
                        raise ValueError("image_dimensions_exceeded")
                    img = ImageOps.exif_transpose(opened)
                    iw, ih = img.size
                    if iw <= 0 or ih <= 0 or iw * ih > MAX_STATIC_SOURCE_PIXELS:
                        raise ValueError("image_dimensions_exceeded")
                    # Support normalized [0..1] coordinates OR absolute pixel coordinates.
                    normalized = (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0)
                    px = int(round(x * iw)) if normalized else int(round(x))
                    py = int(round(y * ih)) if normalized else int(round(y))
                    pw = int(round(w * iw)) if normalized else int(round(w))
                    ph = int(round(h * ih)) if normalized else int(round(h))
                    left = max(0, min(iw - 1, px))
                    top = max(0, min(ih - 1, py))
                    right = max(left + 1, min(iw, left + max(1, pw)))
                    bottom = max(top + 1, min(ih, top + max(1, ph)))
                    if img.mode in ("RGBA", "LA", "PA") or "transparency" in (img.info or {}):
                        rgba = img.convert("RGBA")
                        bg = Image.new("RGBA", rgba.size, "white")
                        bg.alpha_composite(rgba)
                        rgb_img = bg.convert("RGB")
                    else:
                        rgb_img = img.convert("RGB")
                    cropped = rgb_img.crop((left, top, right, bottom))
                    cw, ch = cropped.size
                    # Upscale tiny crops gently for OCR legibility; cap max side at 1536px lossless PNG.
                    max_side = max(cw, ch)
                    if max_side < 360:
                        scale = min(3.0, 480.0 / max(1, max_side))
                        cropped = cropped.resize((int(cw * scale), int(ch * scale)), Image.Resampling.LANCZOS)
                    elif max_side > 1536:
                        cropped.thumbnail((1536, 1536), Image.Resampling.LANCZOS)
                    out = io.BytesIO()
                    cropped.save(out, format="PNG")
                    b64 = base64.b64encode(out.getvalue()).decode("ascii")
                    return b64, cropped.width, cropped.height, iw, ih, (left, top, right, bottom)
            finally:
                Image.MAX_IMAGE_PIXELS = old_limit

        try:
            b64, out_w, out_h, orig_w, orig_h, box = await asyncio.to_thread(_do_crop)
        except Exception as exc:
            return ToolExecutionResult(
                tool_call_id="",
                name="crop_zoom",
                output=json.dumps({"ok": False, "error": f"crop_failed:{type(exc).__name__}"}, ensure_ascii=False),
                is_error=True,
            )

        zoom_id = f"crop_{uuid.uuid4().hex[:8]}"
        att = MediaAttachment(
            media_id=zoom_id,
            kind="image",
            mime_type="image/png",
            data_b64=b64,
            width=out_w,
            height=out_h,
            caption=f"局部放大裁剪 orig={orig_w}x{orig_h} box={box}",
        )
        return ToolExecutionResult(
            tool_call_id="",
            name="crop_zoom",
            output=json.dumps(
                {
                    "ok": True,
                    "source_media_id": media_id,
                    "crop_media_id": zoom_id,
                    "orig_width": orig_w,
                    "orig_height": orig_h,
                    "box_pixels": list(box),
                    "width": out_w,
                    "height": out_h,
                },
                ensure_ascii=False,
            ),
            is_error=False,
            image_attachments=[att],
        )

    registry.register(
        LLMToolSpec(
            name="crop_zoom",
            description=(
                "直接读取无损原图对图片/长截图做局部裁剪放大（支持当前轮及近期历史轮次的原图 media_id 或切片 media_id），"
                "适合看清小字、细节或查看超长图省略的中间区域（坐标支持0~1归一化比例或原图像素值）。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "media_id": {"type": "string", "description": "图片的原图 media_id 或长图切片 media_id（支持近期历史轮次）"},
                    "x": {"type": "number", "description": "左上角 X（0~1比例或原图像素）"},
                    "y": {"type": "number", "description": "左上角 Y（0~1比例或原图像素）"},
                    "width": {"type": "number", "description": "裁剪宽度（0~1比例或原图像素）"},
                    "height": {"type": "number", "description": "裁剪高度（0~1比例或原图像素）"},
                },
                "required": ["media_id", "x", "y", "width", "height"],
            },
            read_only=True,
            is_terminal=False,
        ),
        handle_crop_zoom,
    )

    # 3. generate_image (read_only=False; C8 batch-proof ACL + SQLite idempotency ledger)
    effective_max_prompt = max(1, int(config.image_gen.max_prompt_chars or IMAGE_MAX_PROMPT))

    async def handle_generate_image(args: dict[str, Any], ctx: ToolContext) -> ToolExecutionResult:
        prompt = " ".join(str(args.get("prompt") or "").split()).strip()
        ref_id = str(args.get("reference_msg_id") or "").strip() or None
        if not prompt or len(prompt) > effective_max_prompt:
            return ToolExecutionResult(
                tool_call_id="",
                name="generate_image",
                output=json.dumps(
                    {
                        "ok": False,
                        "error": "invalid_prompt",
                        "message": f"prompt must be 1..{effective_max_prompt} characters.",
                    },
                    ensure_ascii=False,
                ),
                is_error=True,
            )

        allowed, reason, proof_ev = verify_drawing_batch_proof(
            ctx,
            reference_msg_id=ref_id,
            allow_group_humans=effective_allow_humans,
        )
        if not allowed or proof_ev is None:
            return ToolExecutionResult(
                tool_call_id="",
                name="generate_image",
                output=json.dumps(
                    {
                        "ok": False,
                        "error": "drawing_acl_denied",
                        "reason": reason,
                    },
                    ensure_ascii=False,
                ),
                is_error=True,
            )

        request_key = hashlib.sha256(
            f"{ctx.session_key.canonical}|{proof_ev.msg_id}|{prompt[:240]}".encode("utf-8")
        ).hexdigest()[:32]
        claim_state = db.claim_image_request(
            request_key,
            session_key=ctx.session_key.canonical,
            turn_id=ctx.turn_id,
            prompt=prompt,
        )
        if claim_state == "sent":
            return ToolExecutionResult(
                tool_call_id="",
                name="generate_image",
                output=json.dumps(
                    {
                        "ok": True,
                        "status": "already_sent",
                        "request_key": request_key,
                        "message": "This drawing request was already generated and fulfilled.",
                    },
                    ensure_ascii=False,
                ),
                is_error=False,
                payload={"status": "already_sent", "request_key": request_key},
            )
        if claim_state == "pending":
            return ToolExecutionResult(
                tool_call_id="",
                name="generate_image",
                output=json.dumps(
                    {
                        "ok": False,
                        "error": "request_in_progress",
                        "request_key": request_key,
                    },
                    ensure_ascii=False,
                ),
                is_error=True,
            )

        if not ctx.outbound_enabled:
            db.finish_image_request(request_key, "dry_run")
            return ToolExecutionResult(
                tool_call_id="",
                name="generate_image",
                output=json.dumps(
                    {
                        "ok": True,
                        "status": "dry_run",
                        "dry_run": True,
                        "outbound_enabled": False,
                        "request_key": request_key,
                        "proof_msg_id": proof_ev.msg_id,
                        "prompt": prompt,
                        "image_path": None,
                    },
                    ensure_ascii=False,
                ),
                is_error=False,
                payload={
                    "status": "dry_run",
                    "request_key": request_key,
                    "prompt": prompt,
                    "image_path": None,
                    "dry_run": True,
                },
            )

        async def _run_generation() -> bytes:
            if image_generator is not None:
                raw_png = await image_generator(prompt)
                return await asyncio.to_thread(_strip_png_metadata, raw_png)
            img_cfg = config.image_gen
            if not img_cfg.enabled:
                raise ImageGenerationError("image_gen_disabled")
            api_key = img_cfg.get_api_key()
            return await generate_openai_compatible_image(
                prompt,
                api_key=api_key,
                base_url=img_cfg.base_url,
                endpoint_path=img_cfg.endpoint_path,
                model=img_cfg.model,
                size=img_cfg.size,
                response_format=img_cfg.response_format,
                max_prompt_chars=img_cfg.max_prompt_chars,
                timeout_s=img_cfg.timeout_s,
                bypass_proxy=img_cfg.bypass_proxy,
            )

        try:
            if scheduler is not None and hasattr(scheduler, "acquire"):
                async with scheduler.acquire("foreground", provider_key=scheduler_provider_key):
                    png_bytes = await _run_generation()
            else:
                png_bytes = await _run_generation()
        except asyncio.CancelledError:
            db.finish_image_request(request_key, "failed", error="cancelled")
            raise
        except ImageGenerationError as exc:
            if str(exc) == "rate_limited" and scheduler is not None and hasattr(scheduler, "record_429"):
                scheduler.record_429(provider_key=scheduler_provider_key)
            db.finish_image_request(request_key, "failed", error=str(exc))
            return ToolExecutionResult(
                tool_call_id="",
                name="generate_image",
                output=json.dumps(
                    {"ok": False, "error": str(exc), "request_key": request_key},
                    ensure_ascii=False,
                ),
                is_error=True,
            )
        except Exception as exc:
            db.finish_image_request(request_key, "failed", error=type(exc).__name__)
            return ToolExecutionResult(
                tool_call_id="",
                name="generate_image",
                output=json.dumps(
                    {"ok": False, "error": f"generation_failed:{type(exc).__name__}", "request_key": request_key},
                    ensure_ascii=False,
                ),
                is_error=True,
            )

        cache_dir.mkdir(parents=True, exist_ok=True)
        out_path = (cache_dir / f"gen_{request_key[:12]}.png").resolve()
        out_path.write_bytes(png_bytes)

        delivered = False
        delivery_status = "not_dispatched"
        if send_image_fn is not None:
            try:
                receipt = await send_image_fn(ctx, out_path, proof_ev.msg_id)
            except asyncio.CancelledError:
                db.finish_image_request(request_key, "failed", result_path=str(out_path), error="cancelled")
                raise
            except Exception as exc:
                db.finish_image_request(request_key, "failed", result_path=str(out_path), error=f"send_failed:{exc}")
                return ToolExecutionResult(
                    tool_call_id="",
                    name="generate_image",
                    output=json.dumps(
                        {
                            "ok": False,
                            "error": "image_delivery_failed",
                            "delivered": False,
                            "image_path": str(out_path),
                            "request_key": request_key,
                        },
                        ensure_ascii=False,
                    ),
                    is_error=True,
                )

            if isinstance(receipt, dict):
                delivery_status = str(receipt.get("status") or "").strip().lower()
                receipt_error = receipt.get("error")
            else:
                delivery_status = str(getattr(receipt, "status", "") or "").strip().lower()
                receipt_error = getattr(receipt, "error", None)

            if delivery_status in ("sent", "dry_run"):
                delivered = True
                delivered_set = ctx.extra.setdefault("delivered_image_paths", set())
                if isinstance(delivered_set, set):
                    delivered_set.add(str(out_path))
                elif isinstance(delivered_set, list):
                    if str(out_path) not in delivered_set:
                        delivered_set.append(str(out_path))
            else:
                err_note = f"delivery_{delivery_status or 'unknown'}"
                if receipt_error:
                    err_note += f":{receipt_error}"
                db.finish_image_request(request_key, "failed", result_path=str(out_path), error=err_note)
                return ToolExecutionResult(
                    tool_call_id="",
                    name="generate_image",
                    output=json.dumps(
                        {
                            "ok": False,
                            "error": "image_delivery_failed",
                            "delivery_status": delivery_status or "unknown",
                            "delivery_error": receipt_error,
                            "delivered": False,
                            "image_path": str(out_path),
                            "request_key": request_key,
                        },
                        ensure_ascii=False,
                    ),
                    is_error=True,
                )

        ledger_status = "dry_run" if delivery_status == "dry_run" else "sent"
        db.finish_image_request(request_key, ledger_status, result_path=str(out_path))
        note = (
            "图片已直接发送到当前会话，切勿在 emit_reply 中再次附带 image_path，只需简短文字回应或 stay_silent。"
            if delivered
            else "图片已生成至本地路径，可通过 emit_reply 的 image_path 附带发送。"
        )
        return ToolExecutionResult(
            tool_call_id="",
            name="generate_image",
            output=json.dumps(
                {
                    "ok": True,
                    "status": ledger_status,
                    "request_key": request_key,
                    "image_path": str(out_path),
                    "delivered": delivered,
                    "already_delivered": delivered,
                    "note": note,
                    "prompt": prompt,
                },
                ensure_ascii=False,
            ),
            is_error=False,
            payload={
                "status": ledger_status,
                "request_key": request_key,
                "image_path": str(out_path),
                "delivered": delivered,
                "already_delivered": delivered,
                "prompt": prompt,
            },
        )

    registry.register(
        LLMToolSpec(
            name="generate_image",
            description=(
                "使用配置的 OpenAI 兼容生图模型（/images/generations）生成高质量图片（直接编写画面描述 prompt）。"
                "受宿主当前轮画图请求权限、并发调度器与防重复账本保护"
                "（默认群聊仅主人真实@我可触发，私聊仅主人本人；若返回 drawing_acl_denied 请勿重复重试，直接自然说明权限限制即可）；"
                "当返回 delivered=true 时图片已直接发送给对方，请勿在 emit_reply 中再次附带 image_path（只需简短文字回应或 stay_silent）；"
                "仅当 delivered=false 时才可在 emit_reply 中附带 image_path。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "prompt": {
                        "type": "string",
                        "description": f"直接发给生图模型的完整画面描述（<={effective_max_prompt}字符）",
                    },
                    "reference_msg_id": {"type": "string", "description": "可选：触发本次画图请求的真人/主人消息msg_id"},
                },
                "required": ["prompt"],
            },
            read_only=False,
            is_terminal=False,
        ),
        handle_generate_image,
    )
