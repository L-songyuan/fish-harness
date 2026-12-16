"""Unit & integration tests for the Long-Image Vision Pipeline:
- Smart Auto-Overlap Long-Image Slicing (vertical, mega-long, horizontal panorama, static/GIF guards)
- OneBotInboundCodec tiling & lossless original storage wiring
- Lossless original `crop_zoom` (storage_path priority, 36M static cap, 1536px PNG output, cross-turn lookup)
- SurfaceBuilder sequential tile delivery, captions, token estimation & image cutoff preservation
"""

from __future__ import annotations

import base64
import json
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import pytest
from PIL import Image, ImageDraw

from fish_harness.config import HarnessConfig
from fish_harness.engine.loop import AgentLoop, InMemoryEventStore
from fish_harness.engine.surface import (
    SurfaceBuilder,
    build_frozen_system_prompt,
    estimate_messages_tokens,
)
from fish_harness.onebot import (
    MAX_SOURCE_PIXELS,
    MAX_STATIC_SOURCE_PIXELS,
    MediaResolver,
    OneBotActions,
    OneBotInboundCodec,
    has_animation_provenance,
    normalize_image_for_storage,
    slice_long_image,
)
from fish_harness.store.db import HarnessDB
from fish_harness.store.emoji_store import EmojiStore
from fish_harness.tools.builtin_actions import register_action_tools
from fish_harness.tools.builtin_media import register_media_tools
from fish_harness.tools.registry import ToolRegistry
from fish_harness.types import (
    InboundEvent,
    LLMMessage,
    LLMResponse,
    LLMToolCall,
    MediaAttachment,
    SessionEvent,
    SessionKey,
    ToolContext,
)

BOT_QQ = "100001"
OWNER_QQ = "200001"
GROUP_ID = "300001"


def _make_cfg(tmp_path: Path, **overrides: Any) -> HarnessConfig:
    defaults: dict[str, Any] = {
        "data_dir": tmp_path / "data",
        "db_path": tmp_path / "data" / "harness.db",
        "media_cache_dir": tmp_path / "data" / "media",
        "emoji_dir": tmp_path / "data" / "emoji",
        "bot_qq": BOT_QQ,
        "owner_qq": OWNER_QQ,
        "nickname": "FishBot",
        "allowed_group_ids": [GROUP_ID],
        "outbound_enabled": False,
    }
    defaults.update(overrides)
    return HarnessConfig(**defaults)


class _StubTransport:
    def __init__(self) -> None:
        self.outbound_locked = False
        self.outbound_lock_reason = ""

    async def call_action(
        self,
        action_name: str,
        params: Mapping[str, Any],
        *,
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        del action_name, params, timeout
        return {"status": "ok", "retcode": 0, "data": {}}


def _make_png(size: tuple[int, int], color: tuple[int, int, int] = (245, 248, 252)) -> bytes:
    img = Image.new("RGB", size, color)
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_banded_tall_png(
    width: int,
    height: int,
    *,
    markers: Sequence[tuple[int, tuple[int, int, int]]] = (),
) -> bytes:
    """Create a tall PNG with clean background and distinct colored marker bars at given y positions."""
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    # Light horizontal guide lines every 400px so PNG compresses cleanly like a real chat screenshot.
    for y in range(0, height, 400):
        draw.line([(0, y), (width - 1, y)], fill=(220, 226, 234), width=2)
    for y_pos, rgb in markers:
        draw.rectangle((40, y_pos, width - 40, min(height - 1, y_pos + 120)), fill=rgb)
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_animated_tall_gif(size: tuple[int, int] = (400, 1800), frame_count: int = 4) -> bytes:
    frames: List[Image.Image] = []
    for idx in range(frame_count):
        col = (20 + idx * 60, 220 - idx * 40, 80 + idx * 30, 255)
        frame = Image.new("RGBA", size, (255, 255, 255, 255))
        draw = ImageDraw.Draw(frame)
        draw.rectangle((20, 40 + idx * 300, size[0] - 20, 240 + idx * 300), fill=col)
        frames.append(frame)
    buf = BytesIO()
    frames[0].save(
        buf,
        format="GIF",
        save_all=True,
        append_images=frames[1:],
        duration=120,
        loop=0,
        disposal=2,
    )
    return buf.getvalue()


# ---------------------------------------------------------------------------
# 1. Smart Auto-Overlap Slicing Math & Guards (media.py)
# ---------------------------------------------------------------------------


def test_normal_photo_and_small_images_are_not_sliced() -> None:
    # Standard 3:4 portrait photo (1080x1440, ratio 1.33) MUST NOT slice.
    photo = _make_png((1080, 1440), (180, 200, 230))
    assert slice_long_image(photo) is None

    # Small tall sticker (300x1200, height <= 1400) MUST NOT slice.
    small_tall = _make_png((300, 1200), (230, 180, 200))
    assert slice_long_image(small_tall) is None

    # Standard 16:9 desktop screenshot (1920x1080, ratio 1.78 < 2.5) MUST NOT slice.
    desktop = _make_png((1920, 1080), (200, 210, 220))
    assert slice_long_image(desktop) is None


def test_tall_screenshot_auto_slices_with_12pct_overlap_and_zero_horizontal_crush() -> None:
    raw = _make_banded_tall_png(1080, 6200)
    raw_copy = bytes(raw)

    res = slice_long_image(raw)
    assert res is not None
    assert raw == raw_copy  # Original bytes never mutated!
    assert res.orientation == "vertical"
    assert res.orig_width == 1080
    assert res.orig_height == 6200
    assert 5 <= res.total_tiles <= 6
    assert len(res.tiles) == res.total_tiles
    assert res.omitted_ranges == ()

    # Expected tile_h = min(1400, max(900, round(1080 * 1.25))) = 1350, overlap = round(1350 * 0.12) = 162.
    assert res.overlap_px == 162
    assert [t.index for t in res.tiles] == list(range(1, res.total_tiles + 1))

    # Verify full coverage [0..6200], zero horizontal crush, and exact >=12% overlap between sequential tiles.
    assert res.tiles[0].box[1] == 0
    assert res.tiles[-1].box[3] == 6200
    for idx, tile in enumerate(res.tiles):
        left, top, right, bottom = tile.box
        assert (left, right) == (0, 1080)
        assert bottom - top == 1350
        # Vision-encoded width stays >= 1000px (~1080px, NOT crushed to ~220px!).
        assert tile.width >= 1000
        assert max(tile.width, tile.height) <= 1280
        assert len(tile.vision_bytes) <= 320 * 1024
        assert tile.mime_type in ("image/png", "image/jpeg")
        if idx > 0:
            prev_bottom = res.tiles[idx - 1].box[3]
            overlap = prev_bottom - top
            assert overlap >= 162
            assert overlap <= int(1350 * 0.35)  # Uniformly balanced overlap (never 88-92% tail crunch!)
    assert 0.12 <= res.tile_max_overlap_ratio <= 0.35


def test_mega_long_screenshot_emits_first_5_plus_bottom_1_and_exact_omitted_ranges() -> None:
    raw = _make_banded_tall_png(1080, 14000)
    res = slice_long_image(raw)
    assert res is not None
    assert res.orientation == "vertical"
    assert res.orig_width == 1080
    assert res.orig_height == 14000
    assert res.total_tiles > 6
    assert len(res.tiles) == 6

    # First 5 sequential tiles (1..5) PLUS the final bottom tile (N).
    assert [t.index for t in res.tiles] == [1, 2, 3, 4, 5, res.total_tiles]
    assert res.tiles[0].box[1] == 0
    assert res.tiles[-1].box[3] == 14000

    # Exact omitted range matches [tile_5.bottom, tile_last.top].
    expected_omit_start = res.tiles[4].box[3]
    expected_omit_end = res.tiles[5].box[1]
    assert expected_omit_start < expected_omit_end
    assert res.omitted_ranges == ((expected_omit_start, expected_omit_end),)


def test_wide_panorama_slices_left_to_right_cleanly() -> None:
    raw = _make_png((4200, 900), (240, 245, 250))
    res = slice_long_image(raw)
    assert res is not None
    assert res.orientation == "horizontal"
    assert res.orig_width == 4200
    assert res.orig_height == 900
    assert res.omitted_ranges == ()
    assert 4 <= res.total_tiles <= 6
    assert len(res.tiles) == res.total_tiles

    # tile_w = round(900 * 1.25) = 1125, overlap = round(1125 * 0.12) = 135.
    assert res.overlap_px == 135
    assert res.tiles[0].box[0] == 0
    assert res.tiles[-1].box[2] == 4200
    for idx, tile in enumerate(res.tiles):
        left, top, right, bottom = tile.box
        assert (top, bottom) == (0, 900)
        assert right - left == 1125
        # Since 1125 <= 1280, tiles preserve 100% native pixel dimensions!
        assert tile.width == 1125
        assert tile.height == 900
        if idx > 0:
            prev_right = res.tiles[idx - 1].box[2]
            assert prev_right - left >= 135


def test_animated_gif_is_not_sliced_and_uses_storyboard() -> None:
    # Even a tall animated GIF (400x1800, ratio 4.5) MUST NOT be treated as a static long image!
    gif_bytes = _make_animated_tall_gif((400, 1800), frame_count=4)
    assert slice_long_image(gif_bytes) is None

    norm = normalize_image_for_storage(gif_bytes, build_storyboard=True)
    assert norm.animated is True
    assert norm.storyboard is not None
    assert has_animation_provenance(norm.vision_bytes) is True
    assert MAX_STATIC_SOURCE_PIXELS == 36_000_000
    assert MAX_SOURCE_PIXELS == 16_000_000


def test_static_image_between_16m_and_36m_pixels_supported() -> None:
    # 1200 x 16000 = 19.2M pixels (> 16M animated cap, <= 36M static cap).
    raw = _make_png((1200, 16000), (250, 250, 250))
    norm = normalize_image_for_storage(raw, build_storyboard=True)
    assert norm.width == 1200
    assert norm.height == 16000
    assert norm.storage_bytes == raw

    sliced = slice_long_image(norm.storage_bytes)
    assert sliced is not None
    assert len(sliced.tiles) == 6
    assert sliced.total_tiles > 6
    assert len(sliced.omitted_ranges) == 1


# ---------------------------------------------------------------------------
# 2. Inbound Tiling + Lossless Storage Wiring (inbound.py)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_inbound_codec_tiles_long_and_mega_long_images_with_lossless_storage(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    actions = OneBotActions(_StubTransport(), outbound_enabled=False)  # type: ignore[arg-type]
    codec = OneBotInboundCodec(cfg, actions, media_resolver=MediaResolver())

    # A) 1080x6200 tall screenshot -> 6 tiles, single lossless storage_path shared by all tiles.
    tall_png = _make_banded_tall_png(1080, 6200)
    ev = await codec.decode_message_event(
        {
            "post_type": "message",
            "message_type": "private",
            "user_id": int(OWNER_QQ),
            "message_id": 9101,
            "sender": {"user_id": int(OWNER_QQ), "nickname": "Owner"},
            "message": [
                {"type": "text", "data": {"text": "帮我看看这张长图"}},
                {"type": "image", "data": {"base64": base64.b64encode(tall_png).decode("ascii")}},
            ],
        }
    )
    assert ev is not None
    assert len(ev.attachments) == 6
    base_ids = {att.extra["source_media_id"] for att in ev.attachments}
    storage_paths = {att.extra["storage_path"] for att in ev.attachments}
    assert len(base_ids) == 1
    assert len(storage_paths) == 1
    base_id = next(iter(base_ids))
    storage_path = Path(next(iter(storage_paths)))
    assert storage_path.is_file()
    assert storage_path.read_bytes() == tall_png  # Exact lossless original preserved!

    for idx, att in enumerate(ev.attachments, start=1):
        assert att.kind == "image"
        assert att.media_id == f"{base_id}_tile_{idx}"
        assert att.local_path is not None and Path(att.local_path).is_file()
        assert f"_tile_{idx}_vision" in Path(att.local_path).name
        assert att.extra["is_long_image_tile"] is True
        assert att.extra["orig_width"] == 1080
        assert att.extra["orig_height"] == 6200
        assert att.extra["tile_index"] == idx
        assert att.extra["tile_total"] == 6
        assert len(att.extra["tile_box"]) == 4
        assert att.caption is not None
        assert f"长图切片 {idx}/6" in att.caption
        assert f"原图 media_id={base_id}" in att.caption
        assert "1080x6200" in att.caption

    # B) Mega-long 1080x14000 screenshot -> 6 emitted tiles (1..5 + last), last caption notes omitted range & crop_zoom!
    mega_png = _make_banded_tall_png(1080, 14000)
    ev_mega = await codec.decode_message_event(
        {
            "post_type": "message",
            "message_type": "private",
            "user_id": int(OWNER_QQ),
            "message_id": 9102,
            "sender": {"user_id": int(OWNER_QQ), "nickname": "Owner"},
            "message": [
                {"type": "image", "data": {"base64": base64.b64encode(mega_png).decode("ascii")}},
            ],
        }
    )
    assert ev_mega is not None
    assert len(ev_mega.attachments) == 6
    total_tiles = ev_mega.attachments[0].extra["tile_total"]
    assert total_tiles > 6
    assert [a.extra["tile_index"] for a in ev_mega.attachments] == [1, 2, 3, 4, 5, total_tiles]
    last_cap = ev_mega.attachments[-1].caption or ""
    assert "省略" in last_cap
    assert "crop_zoom" in last_cap
    assert ev_mega.attachments[-1].extra["source_media_id"] in last_cap

    # C) Animated tall GIF still emits 1 gif_storyboard attachment (never sliced as long image).
    tall_gif = _make_animated_tall_gif((400, 1800), frame_count=4)
    ev_gif = await codec.decode_message_event(
        {
            "post_type": "message",
            "message_type": "private",
            "user_id": int(OWNER_QQ),
            "message_id": 9103,
            "sender": {"user_id": int(OWNER_QQ), "nickname": "Owner"},
            "message": [
                {"type": "image", "data": {"base64": base64.b64encode(tall_gif).decode("ascii")}},
            ],
        }
    )
    assert ev_gif is not None
    assert len(ev_gif.attachments) == 1
    assert ev_gif.attachments[0].kind == "gif_storyboard"
    assert ev_gif.attachments[0].animated is True


# ---------------------------------------------------------------------------
# 3. Lossless Original `crop_zoom` + Cross-Turn Media Lookup
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_crop_zoom_reads_lossless_storage_path_not_downscaled_local_path_and_supports_cross_turn(
    tmp_path: Path,
) -> None:
    cfg = _make_cfg(tmp_path)
    media_dir = cfg.media_cache_dir
    media_dir.mkdir(parents=True, exist_ok=True)

    # Create a high-res lossless original (1080x6200) with crisp alternating stripe pattern
    # inside a specific target region (x=100..500, y=3000..3400), AND a deliberately blurry/wrong-colored
    # downscaled vision file at `local_path` (all flat blue) so we prove crop_zoom reads `storage_path`!
    orig_img = Image.new("RGB", (1080, 6200), (255, 255, 255))
    orig_arr = np.asarray(orig_img).copy()
    # Paint crisp high-frequency checkerboard / tiny-text proxy in [y=3000..3400, x=100..500]
    for dy in range(400):
        for dx in range(400):
            if (dx // 2 + dy // 2) % 2 == 0:
                orig_arr[3000 + dy, 100 + dx] = (10, 200, 30)  # vivid green
            else:
                orig_arr[3000 + dy, 100 + dx] = (240, 240, 240)
    orig_img = Image.fromarray(orig_arr, mode="RGB")
    storage_file = media_dir / "lossless_orig.png"
    orig_img.save(storage_file, format="PNG")

    # Downscaled/distractor tile vision file at local_path (solid blue -> would fail pixel check if read!).
    downscaled_file = media_dir / "tile_3_vision.jpg"
    Image.new("RGB", (220, 1280), (0, 0, 255)).save(downscaled_file, format="JPEG", quality=60)

    tile_att = MediaAttachment(
        media_id="m_long_img_0_deadbeef_tile_3",
        kind="image",
        mime_type="image/jpeg",
        local_path=str(downscaled_file),
        data_b64=base64.b64encode(downscaled_file.read_bytes()).decode("ascii"),
        width=220,
        height=1280,
        extra={
            "storage_path": str(storage_file),
            "source_media_id": "m_long_img_0_deadbeef",
            "orig_width": 1080,
            "orig_height": 6200,
            "is_long_image_tile": True,
        },
    )

    with HarnessDB(tmp_path / "data" / "crop.db") as db:
        emoji_store = EmojiStore(db, cfg.emoji_dir)
        reg = ToolRegistry()
        register_media_tools(reg, config=cfg, db=db, emoji_store=emoji_store, media_cache_dir=media_dir)
        reg.freeze()

        sk = SessionKey(chat_type="private", chat_id=OWNER_QQ)
        inbound_ev = InboundEvent(
            event_id="e1",
            msg_id="m_long",
            session_key=sk,
            timestamp=100.0,
            sender_id=OWNER_QQ,
            sender_role="owner",
            text="看中间",
            attachments=[tile_att],
        )

        # 1) Lookup by `source_media_id` in current turn -> MUST read lossless `storage_path`!
        ctx_curr = ToolContext(
            session_key=sk,
            turn_id="t1",
            inbound_batch=[inbound_ev],
            owner_qq=cfg.owner_qq,
            bot_qq=cfg.bot_qq,
        )
        res_src = await reg.execute(
            LLMToolCall(
                id="c_src",
                name="crop_zoom",
                arguments=json.dumps(
                    {"media_id": "m_long_img_0_deadbeef", "x": 100, "y": 3000, "width": 400, "height": 400}
                ),
            ),
            ctx_curr,
        )
        assert res_src.is_error is False
        out_src = json.loads(res_src.output)
        assert out_src["ok"] is True
        assert out_src["orig_width"] == 1080
        assert out_src["orig_height"] == 6200
        assert out_src["box_pixels"] == [100, 3000, 500, 3400]
        assert out_src["width"] == 400
        assert out_src["height"] == 400
        assert len(res_src.image_attachments) == 1
        crop_bytes = base64.b64decode(res_src.image_attachments[0].data_b64 or "")
        with Image.open(BytesIO(crop_bytes)) as crop_im:
            assert crop_im.format == "PNG"
            assert crop_im.size == (400, 400)
            # Pixel-exact match against lossless original (NOT blue downscaled file!).
            crop_arr = np.asarray(crop_im)
            assert np.array_equal(crop_arr, orig_arr[3000:3400, 100:500])

        # 2) Lookup by tile `media_id` ALSO reads lossless `storage_path`!
        res_tile = await reg.execute(
            LLMToolCall(
                id="c_tile",
                name="crop_zoom",
                arguments=json.dumps(
                    {"media_id": "m_long_img_0_deadbeef_tile_3", "x": 100, "y": 3000, "width": 400, "height": 400}
                ),
            ),
            ctx_curr,
        )
        assert res_tile.is_error is False
        out_tile = json.loads(res_tile.output)
        assert out_tile["orig_width"] == 1080
        assert out_tile["orig_height"] == 6200
        assert out_tile["box_pixels"] == [100, 3000, 500, 3400]

        # 3) Output max_side up to 1536 lossless PNG!
        res_hi = await reg.execute(
            LLMToolCall(
                id="c_hi",
                name="crop_zoom",
                arguments=json.dumps(
                    {"media_id": "m_long_img_0_deadbeef", "x": 0, "y": 2500, "width": 1080, "height": 1500}
                ),
            ),
            ctx_curr,
        )
        assert res_hi.is_error is False
        out_hi = json.loads(res_hi.output)
        assert out_hi["width"] == 1080
        assert out_hi["height"] == 1500  # Preserved > 1280 up to 1536!

        # 4) Cross-turn lookup via `ctx.extra["recent_media_attachments"]` (empty inbound_batch attachments).
        stripped_hist_att = tile_att.model_copy(update={"data_b64": None})
        ctx_next_turn = ToolContext(
            session_key=sk,
            turn_id="t2",
            inbound_batch=[
                InboundEvent(
                    event_id="e2",
                    msg_id="m_followup",
                    session_key=sk,
                    timestamp=200.0,
                    sender_id=OWNER_QQ,
                    sender_role="owner",
                    text="把上一张图的中间再放大看看",
                    attachments=[],
                )
            ],
            owner_qq=cfg.owner_qq,
            bot_qq=cfg.bot_qq,
            extra={"recent_media_attachments": [stripped_hist_att]},
        )
        res_cross = await reg.execute(
            LLMToolCall(
                id="c_cross",
                name="crop_zoom",
                arguments=json.dumps(
                    {"media_id": "m_long_img_0_deadbeef", "x": 100, "y": 3000, "width": 400, "height": 400}
                ),
            ),
            ctx_next_turn,
        )
        assert res_cross.is_error is False
        out_cross = json.loads(res_cross.output)
        assert out_cross["ok"] is True
        assert out_cross["orig_width"] == 1080
        assert out_cross["orig_height"] == 6200


@pytest.mark.asyncio
async def test_agent_loop_populates_recent_media_attachments_for_cross_turn_crop_zoom(tmp_path: Path) -> None:
    """End-to-end 2-turn AgentLoop test: Turn 1 sends mega-long screenshot, Turn 2 runs crop_zoom on omitted middle."""
    cfg = _make_cfg(tmp_path)
    actions = OneBotActions(_StubTransport(), outbound_enabled=False)  # type: ignore[arg-type]
    codec = OneBotInboundCodec(cfg, actions, media_resolver=MediaResolver())

    # Paint a distinctive crimson band inside the omitted middle range (y=8000..8120) of a 1080x14000 PNG.
    crimson = (215, 25, 45)
    mega_png = _make_banded_tall_png(1080, 14000, markers=[(8000, crimson)])
    ev_turn1 = await codec.decode_message_event(
        {
            "post_type": "message",
            "message_type": "private",
            "user_id": int(OWNER_QQ),
            "message_id": 9201,
            "sender": {"user_id": int(OWNER_QQ), "nickname": "Owner"},
            "message": [
                {"type": "text", "data": {"text": "先发一张超长截图"}},
                {"type": "image", "data": {"base64": base64.b64encode(mega_png).decode("ascii")}},
            ],
        }
    )
    assert ev_turn1 is not None
    source_media_id = ev_turn1.attachments[0].extra["source_media_id"]

    with HarnessDB(tmp_path / "data" / "loop.db") as db:
        emoji_store = EmojiStore(db, cfg.emoji_dir)
        reg = ToolRegistry()
        register_action_tools(reg, config=cfg, emoji_store=emoji_store)
        register_media_tools(reg, config=cfg, db=db, emoji_store=emoji_store, media_cache_dir=cfg.media_cache_dir)
        reg.freeze()

        seen_crop_images: list[bytes] = []

        class CrossTurnProvider:
            def __init__(self) -> None:
                self.calls = 0

            async def chat(self, messages: Sequence[LLMMessage], **kwargs: Any) -> LLMResponse:
                del kwargs
                self.calls += 1
                if self.calls == 1:
                    # Turn 1: acknowledge long image.
                    return LLMResponse(
                        reasoning_content="看到了超长图首尾切片",
                        tool_calls=[
                            LLMToolCall(
                                id="t1_rep",
                                name="emit_reply",
                                arguments=json.dumps({"bubbles": [{"text": "收到超长图啦"}]}, ensure_ascii=False),
                            )
                        ],
                    )
                if self.calls == 2:
                    # Turn 2 Round 1: call crop_zoom on Turn 1's source_media_id in omitted middle range!
                    return LLMResponse(
                        reasoning_content="调用crop_zoom查看上一轮超长图省略的y=8000区域",
                        tool_calls=[
                            LLMToolCall(
                                id="t2_crop",
                                name="crop_zoom",
                                arguments=json.dumps(
                                    {"media_id": source_media_id, "x": 100, "y": 8000, "width": 400, "height": 120}
                                ),
                            )
                        ],
                    )
                # Turn 2 Round 2: verify the cropped PNG was returned to the model!
                for m in messages:
                    if m.role == "user" and isinstance(m.content, list):
                        for part in m.content:
                            if part.get("type") == "image_url":
                                url = str(part["image_url"]["url"])
                                if "," in url:
                                    seen_crop_images.append(base64.b64decode(url.split(",", 1)[1]))
                return LLMResponse(
                    reasoning_content="看到了中间红色区域",
                    tool_calls=[
                        LLMToolCall(
                            id="t2_rep",
                            name="emit_reply",
                            arguments=json.dumps({"bubbles": [{"text": "放大看到中间红色横条了"}]}, ensure_ascii=False),
                        )
                    ],
                )

        store = InMemoryEventStore()
        loop = AgentLoop(cfg, CrossTurnProvider(), reg, event_store=store)  # type: ignore[arg-type]
        sk = ev_turn1.session_key

        out1 = await loop.run_turn(sk, [ev_turn1], dry_run=True)
        assert out1.action_taken == "emit_reply"

        ev_turn2 = InboundEvent(
            event_id="e_turn2",
            msg_id="9202",
            session_key=sk,
            timestamp=ev_turn1.timestamp + 15.0,
            sender_id=OWNER_QQ,
            sender_role="owner",
            text="帮我放大看看刚才那张超长图中间 y=8000 那块是什么颜色",
            attachments=[],
        )
        out2 = await loop.run_turn(sk, [ev_turn2], dry_run=True)
        assert out2.action_taken == "emit_reply"
        assert any(tc["name"] == "crop_zoom" and tc["is_error"] is False for tc in out2.trace.tool_calls_log)
        assert seen_crop_images, "Expected crop_zoom PNG to be injected into Round 2 Surface!"
        with Image.open(BytesIO(seen_crop_images[-1])) as cropped_im:
            # Verify the cropped center pixel matches our crimson marker painted at y=8000!
            px = cropped_im.convert("RGB").getpixel((cropped_im.width // 2, cropped_im.height // 2))
            assert px == crimson


# ---------------------------------------------------------------------------
# 4. SurfaceBuilder Tile Ordering, Captions & Cutoff Preservation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_surface_builder_delivers_all_tiles_in_order_and_preserves_newest_burst(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path, recent_image_turns_keep=4)
    actions = OneBotActions(_StubTransport(), outbound_enabled=False)  # type: ignore[arg-type]
    codec = OneBotInboundCodec(cfg, actions, media_resolver=MediaResolver())

    tall_png = _make_banded_tall_png(1080, 6200)
    ev_long = await codec.decode_message_event(
        {
            "post_type": "message",
            "message_type": "group",
            "group_id": int(GROUP_ID),
            "user_id": int(OWNER_QQ),
            "message_id": 9302,
            "sender": {"user_id": int(OWNER_QQ), "nickname": "Owner"},
            "message": [
                {"type": "text", "data": {"text": "看看长图"}},
                {"type": "image", "data": {"base64": base64.b64encode(tall_png).decode("ascii")}},
            ],
        }
    )
    assert ev_long is not None
    assert len(ev_long.attachments) == 6

    sk = ev_long.session_key
    store = InMemoryEventStore()
    # Older turn with 1 normal image.
    old_img = MediaAttachment(
        media_id="old_single",
        kind="image",
        mime_type="image/png",
        data_b64=base64.b64encode(_make_png((64, 64), (10, 20, 30))).decode("ascii"),
    )
    store.append(
        SessionEvent(
            session_key=sk,
            kind="inbound_batch",
            timestamp=100.0,
            payload={
                "events": [
                    InboundEvent(
                        event_id="e_old",
                        msg_id="9301",
                        session_key=sk,
                        timestamp=100.0,
                        sender_id=OWNER_QQ,
                        sender_role="owner",
                        text="旧图",
                        attachments=[old_img],
                    ).model_dump()
                ]
            },
        )
    )
    store.append(
        SessionEvent(
            session_key=sk,
            kind="assistant_turn",
            timestamp=101.0,
            payload={"content": "收到旧图", "reasoning_content": "r1"},
        )
    )
    # Newest turn with 6-tile long image (> recent_image_turns_keep=4).
    store.append(
        SessionEvent(
            session_key=sk,
            kind="inbound_batch",
            timestamp=200.0,
            payload={"events": [ev_long.model_dump()]},
        )
    )

    builder = SurfaceBuilder(cfg)
    events = store.list_events(sk)
    cutoff = builder.compute_image_cutoff_seq(events)
    assert cutoff == 2  # Old turn pruned because 6 + 1 > 4, newest 6-tile turn kept intact!

    messages = builder.build(events)
    newest_user = messages[-1]
    assert newest_user.role == "user"
    assert isinstance(newest_user.content, list)

    image_urls = [p["image_url"]["url"] for p in newest_user.content if p.get("type") == "image_url"]
    text_parts = [str(p.get("text") or "") for p in newest_user.content if p.get("type") == "text"]

    # ALL 6 tiles of the newest long image are delivered in exact 1..6 order!
    assert len(image_urls) == 6
    expected_urls = [att.to_data_url() for att in ev_long.attachments]
    assert image_urls == expected_urls

    # Every tile caption appears in order and older image URL was pruned.
    joined_texts = "\n".join(text_parts)
    positions = [joined_texts.find(f"长图切片 {i}/6") for i in range(1, 7)]
    assert all(pos >= 0 for pos in positions)
    assert positions == sorted(positions)

    all_urls_in_surface = [
        p["image_url"]["url"]
        for m in messages
        if isinstance(m.content, list)
        for p in m.content
        if p.get("type") == "image_url"
    ]
    assert len(all_urls_in_surface) == 6  # Old turn's image pruned, all 6 tiles intact.

    # Vision token estimate scales properly with all 6 tiles (>= 6000 tokens).
    assert estimate_messages_tokens([newest_user]) >= 6000

    # Frozen system prompt mentions crop_zoom & remains deterministic.
    p1 = build_frozen_system_prompt(cfg)
    p2 = build_frozen_system_prompt(cfg)
    assert p1 == p2
    assert "crop_zoom" in p1
