"""Multimodal media normalization, animated storyboard synthesis, and bounded resolver.

Key invariants (Contract C6):
- Animated GIF / WebP / APNG -> chronological <= 8-frame PNG contact sheet using
  float32 MSE keyframe selection and transparent disposal compositing onto white.
- Static images remain byte-identical without animation labels.
- ``normalize_image_for_storage()`` cleanly normalizes ``MPO`` (multi-picture JPEG)
  and ``GIF`` images via Pillow RGB/PNG so storage never crashes on MPO/GIF formats.
- Bounded HTTP / base64 / local-file resolver with OneBot ``get_image`` RPC fallback
  for expiring QQ CDN URLs.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from io import BytesIO
from math import ceil, isfinite, sqrt
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, Iterator, List, Mapping, Optional, Tuple
from urllib.parse import unquote, urlsplit
import asyncio
import base64
import binascii
import hashlib
import logging
import time

from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError
from PIL.PngImagePlugin import PngInfo
import numpy as np

try:
    import aiohttp

    AIOHTTP_AVAILABLE = True
except ImportError:  # pragma: no cover
    aiohttp = None  # type: ignore[assignment]
    AIOHTTP_AVAILABLE = False


logger = logging.getLogger("fish_harness.onebot.media")

_MEDIA_DOWNLOAD_STATS: ContextVar[Optional[Dict[str, Any]]] = ContextVar(
    "fish_harness_media_download_stats", default=None
)


@contextmanager
def track_media_download_stats() -> Iterator[Dict[str, Any]]:
    """Track per-decode media HTTP download timing and errors in the current async context."""
    stats: Dict[str, Any] = {"download_ms": 0.0, "download_error": None}
    token = _MEDIA_DOWNLOAD_STATS.set(stats)
    try:
        yield stats
    finally:
        _MEDIA_DOWNLOAD_STATS.reset(token)

MAX_INPUT_BYTES = 16 * 1024 * 1024
MAX_SOURCE_PIXELS = 16_000_000
MAX_STATIC_SOURCE_PIXELS = 36_000_000
MAX_SCAN_FRAMES = 240
MAX_TOTAL_DECODE_PIXELS = 256_000_000
MAX_DURATION_MS = 30 * 60 * 1000
MAX_STORYBOARD_FRAMES = 8
MAX_STORYBOARD_SIDE = 1536
MAX_VISION_SIDE = 1280
MAX_VISION_BYTES = 256 * 1024
VISION_JPEG_QUALITY = 85
LONG_IMAGE_VERTICAL_MIN_HEIGHT = 1400
LONG_IMAGE_VERTICAL_MIN_RATIO = 2.2
LONG_IMAGE_HORIZONTAL_MIN_WIDTH = 1600
LONG_IMAGE_HORIZONTAL_MIN_RATIO = 2.5
LONG_IMAGE_MAX_AUTO_TILES = 6
LONG_IMAGE_OVERLAP_RATIO = 0.12
LONG_IMAGE_MAX_TILE_SIDE = 1280
LONG_IMAGE_MAX_TILE_BYTES = 320 * 1024
DEFAULT_FRAME_DURATION_MS = 100
SIMILARITY_MSE = 1.0
LABEL_HEIGHT = 24
HEADER_HEIGHT = 38
GUTTER = 6

STORYBOARD_METADATA_KEY = "fish_harness_animation_storyboard"
STORYBOARD_METADATA_VALUE = "sampled_frames_v1"

DEFAULT_DOWNLOAD_TIMEOUT_SEC = 15.0


@dataclass(frozen=True)
class AnimationStoryboard:
    """Result of sampling an animated image into a chronological contact sheet."""

    png_bytes: bytes
    frame_indices: Tuple[int, ...]
    timestamps_ms: Tuple[int, ...]
    duration_ms: int
    source_frame_count: int


@dataclass(frozen=True)
class LongImageTile:
    """A single vision-ready overlapping tile sliced from a long static image."""

    index: int
    total_tiles: int
    box: Tuple[int, int, int, int]
    vision_bytes: bytes
    mime_type: str
    width: int
    height: int


@dataclass(frozen=True)
class LongImageSliceResult:
    """Result of slicing a tall or ultra-wide static image into overlapping tiles."""

    orientation: str  # "vertical" or "horizontal"
    orig_width: int
    orig_height: int
    total_tiles: int
    tiles: Tuple[LongImageTile, ...]
    omitted_ranges: Tuple[Tuple[int, int], ...] = ()
    overlap_px: int = 0
    tile_max_overlap_ratio: float = 0.0


@dataclass(frozen=True)
class NormalizedImage:
    """Image representation normalized safely for storage & vision model ingestion."""

    raw_bytes: bytes
    storage_bytes: bytes
    vision_bytes: bytes
    mime_type: str
    vision_mime_type: str
    source_format: str
    width: int
    height: int
    animated: bool
    frame_count: int
    sha256: str
    storyboard: Optional[AnimationStoryboard] = None
    vision_width: int = 0
    vision_height: int = 0


def detect_image_mime(raw_bytes: bytes) -> str:
    """Detect image MIME type from magic header bytes."""
    if raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if raw_bytes.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if raw_bytes.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if len(raw_bytes) >= 12 and raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP":
        return "image/webp"
    if raw_bytes.startswith(b"BM"):
        return "image/bmp"
    return "application/octet-stream"


def has_animation_provenance(image_bytes: bytes) -> bool:
    """Return True strictly from real animation headers or storyboard PNG metadata."""
    try:
        with Image.open(BytesIO(image_bytes)) as image:
            info = image.info
            if (
                info.get(STORYBOARD_METADATA_KEY) == STORYBOARD_METADATA_VALUE
                or info.get("comment") == STORYBOARD_METADATA_VALUE.encode("ascii")
            ):
                return True
            return bool(image.format in {"GIF", "WEBP", "PNG"} and getattr(image, "is_animated", False))
    except (UnidentifiedImageError, OSError, ValueError):
        return False


def _rgb_frame(image: Image.Image) -> Image.Image:
    """Composite transparency onto white after Pillow applies animation disposal."""
    rgba = image.convert("RGBA")
    background = Image.new("RGBA", rgba.size, "white")
    background.alpha_composite(rgba)
    return background.convert("RGB")


def _encode_vision_bounded(
    image: Image.Image,
    *,
    max_side: int = MAX_VISION_SIDE,
    max_bytes: int = MAX_VISION_BYTES,
    allow_png_if_smaller: bool = False,
    pnginfo: Optional[PngInfo] = None,
    jpeg_qualities: Tuple[int, ...] = (VISION_JPEG_QUALITY, 75, 65),
) -> Tuple[bytes, str, int, int]:
    """Resize and compress a vision-facing image so dimensions <= max_side and bytes <= max_bytes."""
    rgb = _rgb_frame(image) if image.mode != "RGB" else image.copy()
    if max(rgb.width, rgb.height) > max_side:
        rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)

    png_bytes: Optional[bytes] = None
    if allow_png_if_smaller or pnginfo is not None:
        pbuf = BytesIO()
        if pnginfo is not None:
            rgb.save(pbuf, format="PNG", optimize=True, pnginfo=pnginfo)
        else:
            rgb.save(pbuf, format="PNG", optimize=True)
        cand_png = pbuf.getvalue()
        if len(cand_png) <= max_bytes:
            png_bytes = cand_png

    best_jpeg: Optional[bytes] = None
    best_w, best_h = rgb.width, rgb.height
    for quality in jpeg_qualities:
        jbuf = BytesIO()
        rgb.save(jbuf, format="JPEG", quality=quality, optimize=True)
        cand = jbuf.getvalue()
        best_jpeg = cand
        best_w, best_h = rgb.width, rgb.height
        if len(cand) <= max_bytes:
            if png_bytes is not None and len(png_bytes) <= len(cand):
                return png_bytes, "image/png", rgb.width, rgb.height
            return cand, "image/jpeg", rgb.width, rgb.height

    if png_bytes is not None:
        return png_bytes, "image/png", rgb.width, rgb.height

    # Progressive resize fallback if even the lowest JPEG quality exceeded max_bytes.
    for side in (960, 720, 512, 384):
        if max(rgb.width, rgb.height) > side:
            scaled = rgb.copy()
            scaled.thumbnail((side, side), Image.Resampling.LANCZOS)
        else:
            scaled = rgb
        jbuf = BytesIO()
        scaled.save(jbuf, format="JPEG", quality=70, optimize=True)
        cand = jbuf.getvalue()
        best_jpeg = cand
        best_w, best_h = scaled.width, scaled.height
        if len(cand) <= max_bytes:
            return cand, "image/jpeg", scaled.width, scaled.height

    assert best_jpeg is not None
    return best_jpeg, "image/jpeg", best_w, best_h


def _encode_vision_image(
    image: Image.Image,
    *,
    max_side: int = LONG_IMAGE_MAX_TILE_SIDE,
    max_bytes: int = LONG_IMAGE_MAX_TILE_BYTES,
    allow_png_if_smaller: bool = True,
    pnginfo: Optional[PngInfo] = None,
) -> Tuple[bytes, str, int, int]:
    """Encode a high-legibility vision tile (JPEG quality 88 -> 80 -> 72, preferring PNG when smaller)."""
    return _encode_vision_bounded(
        image,
        max_side=max_side,
        max_bytes=max_bytes,
        allow_png_if_smaller=allow_png_if_smaller,
        pnginfo=pnginfo,
        jpeg_qualities=(88, 80, 72),
    )


def _compute_axis_windows(total_len: int, tile_len: int, overlap: int) -> List[Tuple[int, int]]:
    """Compute uniformly distributed overlapping [start, end] intervals covering [0, total_len]."""
    if total_len <= tile_len:
        return [(0, total_len)]
    eff_step = max(1, tile_len - overlap)
    n = max(2, ceil((total_len - overlap) / eff_step))
    stride = (total_len - tile_len) / float(n - 1)
    windows: List[Tuple[int, int]] = []
    for idx in range(n):
        if idx == 0:
            start = 0
        elif idx == n - 1:
            start = max(0, total_len - tile_len)
        else:
            start = max(0, min(total_len - tile_len, int(round(idx * stride))))
        end = start + tile_len
        if not windows or windows[-1] != (start, end):
            windows.append((start, end))
    return windows


def slice_long_image(
    image_bytes: bytes,
    *,
    max_auto_tiles: int = LONG_IMAGE_MAX_AUTO_TILES,
    overlap_ratio: float = LONG_IMAGE_OVERLAP_RATIO,
    max_tile_side: int = LONG_IMAGE_MAX_TILE_SIDE,
    max_tile_bytes: int = LONG_IMAGE_MAX_TILE_BYTES,
) -> Optional[LongImageSliceResult]:
    """Auto-slice a tall vertical or wide horizontal static image into overlapping vision tiles.

    Returns ``None`` for animated images, storyboards, small/sticker images, or normal aspect ratios.
    Never mutates ``image_bytes`` (the caller retains full lossless original bytes untouched).
    """
    if not isinstance(image_bytes, bytes):
        raise ValueError("Image input must be bytes")
    if not image_bytes:
        return None
    if isinstance(max_auto_tiles, bool) or not isinstance(max_auto_tiles, int) or max_auto_tiles < 2:
        raise ValueError("max_auto_tiles must be an integer >= 2")
    if (
        isinstance(overlap_ratio, bool)
        or not isinstance(overlap_ratio, (int, float))
        or not isfinite(overlap_ratio)
        or not (0.0 <= float(overlap_ratio) < 0.5)
    ):
        raise ValueError("overlap_ratio must be in [0.0, 0.5)")

    try:
        with Image.open(BytesIO(image_bytes)) as source:
            source_format = str(source.format or "").upper()
            info = source.info or {}
            if (
                info.get(STORYBOARD_METADATA_KEY) == STORYBOARD_METADATA_VALUE
                or info.get("comment") == STORYBOARD_METADATA_VALUE.encode("ascii")
            ):
                return None
            if source_format in {"GIF", "WEBP", "PNG"} and getattr(source, "is_animated", False):
                return None

            raw_w, raw_h = source.size
            if raw_w <= 0 or raw_h <= 0 or raw_w * raw_h > MAX_STATIC_SOURCE_PIXELS:
                raise ValueError("Static image pixel dimensions exceed safety limit")

            transposed = ImageOps.exif_transpose(source)
            orig_w, orig_h = transposed.size
            if orig_w <= 0 or orig_h <= 0 or orig_w * orig_h > MAX_STATIC_SOURCE_PIXELS:
                raise ValueError("Static image pixel dimensions exceed safety limit")

            is_vertical = (
                orig_h > LONG_IMAGE_VERTICAL_MIN_HEIGHT
                and (orig_h / float(orig_w)) >= LONG_IMAGE_VERTICAL_MIN_RATIO
            )
            is_horizontal = (
                orig_w > LONG_IMAGE_HORIZONTAL_MIN_WIDTH
                and (orig_w / float(orig_h)) >= LONG_IMAGE_HORIZONTAL_MIN_RATIO
            )
            if not is_vertical and not is_horizontal:
                return None

            orientation = "vertical" if is_vertical else "horizontal"
            if orientation == "vertical":
                tile_len = max(900, min(1400, int(round(orig_w * 1.25))))
                overlap = max(80, int(round(tile_len * float(overlap_ratio))))
                windows = _compute_axis_windows(orig_h, tile_len, overlap)
            else:
                tile_len = max(900, min(1400, int(round(orig_h * 1.25))))
                overlap = max(80, int(round(tile_len * float(overlap_ratio))))
                windows = _compute_axis_windows(orig_w, tile_len, overlap)

            total_tiles = len(windows)
            if total_tiles < 2:
                return None

            if total_tiles <= max_auto_tiles:
                selected_zero_indices = list(range(total_tiles))
                omitted_ranges: Tuple[Tuple[int, int], ...] = ()
            else:
                # Emit first (max_auto_tiles - 1) sequential tiles PLUS the final ending tile.
                head_count = max_auto_tiles - 1
                selected_zero_indices = [*range(head_count), total_tiles - 1]
                covered_head_end = windows[head_count - 1][1]
                tail_start = windows[total_tiles - 1][0]
                if covered_head_end < tail_start:
                    omitted_ranges = ((covered_head_end, tail_start),)
                else:
                    omitted_ranges = ()

            rgb_full = _rgb_frame(transposed)
            tiles: List[LongImageTile] = []
            for zero_idx in selected_zero_indices:
                lo, hi = windows[zero_idx]
                if orientation == "vertical":
                    box = (0, lo, orig_w, hi)
                else:
                    box = (lo, 0, hi, orig_h)
                tile_img = rgb_full.crop(box)
                v_bytes, v_mime, vw, vh = _encode_vision_image(
                    tile_img,
                    max_side=max_tile_side,
                    max_bytes=max_tile_bytes,
                    allow_png_if_smaller=True,
                )
                tiles.append(
                    LongImageTile(
                        index=zero_idx + 1,
                        total_tiles=total_tiles,
                        box=box,
                        vision_bytes=v_bytes,
                        mime_type=v_mime,
                        width=vw,
                        height=vh,
                    )
                )

            max_overlap_ratio = 0.0
            for prev_win, curr_win in zip(windows, windows[1:]):
                ov = max(0, prev_win[1] - curr_win[0])
                win_len = max(1, curr_win[1] - curr_win[0])
                max_overlap_ratio = max(max_overlap_ratio, ov / float(win_len))

            return LongImageSliceResult(
                orientation=orientation,
                orig_width=orig_w,
                orig_height=orig_h,
                total_tiles=total_tiles,
                tiles=tuple(tiles),
                omitted_ranges=omitted_ranges,
                overlap_px=overlap,
                tile_max_overlap_ratio=round(max_overlap_ratio, 4),
            )
    except (Image.DecompressionBombError, UnidentifiedImageError, OSError, EOFError, SyntaxError):
        return None


def _signature(image: Image.Image) -> np.ndarray:
    return np.asarray(image.resize((64, 64), Image.Resampling.BILINEAR), dtype=np.float32)


def _mse(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.mean(np.square(left - right), dtype=np.float32))


def _choose_indices(
    signatures: List[np.ndarray],
    timestamps: List[int],
    max_frames: int,
    similarity_threshold: float,
) -> List[int]:
    selected = [0, len(signatures) - 1]
    while len(selected) < min(max_frames, len(signatures)):
        candidates = [
            idx
            for idx in range(1, len(signatures) - 1)
            if idx not in selected
            and all(_mse(signatures[idx], signatures[other]) > similarity_threshold for other in selected)
        ]
        if not candidates:
            break
        selected.append(
            max(candidates, key=lambda idx: min(abs(timestamps[idx] - timestamps[j]) for j in selected))
        )
    return sorted(selected)


def build_animation_storyboard(
    image_bytes: bytes,
    max_frames: int = MAX_STORYBOARD_FRAMES,
    max_side: int = MAX_STORYBOARD_SIDE,
    similarity_threshold: float = SIMILARITY_MSE,
) -> Optional[AnimationStoryboard]:
    """Return a labeled PNG contact sheet for an animated GIF/WebP/APNG, or ``None`` if static."""
    if not isinstance(image_bytes, bytes):
        raise ValueError("Animation input must be bytes")
    if isinstance(max_frames, bool) or not isinstance(max_frames, int) or not 2 <= max_frames <= MAX_STORYBOARD_FRAMES:
        raise ValueError("max_frames must be between 2 and 8")
    if isinstance(max_side, bool) or not isinstance(max_side, int) or not 384 <= max_side <= MAX_STORYBOARD_SIDE:
        raise ValueError("max_side must be between 384 and 1536")
    if (
        isinstance(similarity_threshold, bool)
        or not isinstance(similarity_threshold, (int, float))
        or not isfinite(similarity_threshold)
        or similarity_threshold < 0
    ):
        raise ValueError("similarity_threshold must be a finite nonnegative number")

    decoded_pixels = 0

    def check_frame(img: Image.Image) -> None:
        nonlocal decoded_pixels
        pixels = img.width * img.height
        if pixels <= 0 or pixels > MAX_SOURCE_PIXELS:
            raise ValueError("Animation source pixel limit exceeded")
        decoded_pixels += pixels
        if decoded_pixels > MAX_TOTAL_DECODE_PIXELS:
            raise ValueError("Animation total decode pixel limit exceeded")

    try:
        signatures: List[np.ndarray] = []
        timestamps: List[int] = []
        duration_ms = 0

        with Image.open(BytesIO(image_bytes)) as source:
            if source.format not in {"GIF", "WEBP", "PNG"} or not getattr(source, "is_animated", False):
                return None
            if len(image_bytes) > MAX_INPUT_BYTES:
                raise ValueError("Animation input exceeds 16 MiB")

            index = 0
            while True:
                try:
                    source.seek(index)
                except EOFError:
                    break
                if index >= MAX_SCAN_FRAMES:
                    raise ValueError("Animation frame scan limit exceeded")
                check_frame(source)
                source.load()
                raw_duration = source.info.get("duration", DEFAULT_FRAME_DURATION_MS)
                try:
                    frame_duration = float(
                        DEFAULT_FRAME_DURATION_MS if raw_duration is None else raw_duration
                    )
                except (TypeError, ValueError):
                    frame_duration = float(DEFAULT_FRAME_DURATION_MS)
                if not isfinite(frame_duration) or frame_duration < 0:
                    frame_duration = float(DEFAULT_FRAME_DURATION_MS)
                frame_duration_ms = max(1, round(frame_duration)) if frame_duration > 0 else DEFAULT_FRAME_DURATION_MS
                timestamps.append(duration_ms)
                duration_ms += frame_duration_ms
                if duration_ms > MAX_DURATION_MS:
                    raise ValueError("Animation playback duration limit exceeded")
                signatures.append(_signature(_rgb_frame(source)))
                index += 1

        if len(signatures) <= 1:
            return None

        indices = _choose_indices(signatures, timestamps, max_frames, float(similarity_threshold))
        columns = ceil(sqrt(len(indices)))
        rows = ceil(len(indices) / columns)
        cell_width = (max_side - GUTTER * (columns + 1)) // columns
        cell_height = (max_side - HEADER_HEIGHT - GUTTER * (rows + 1)) // rows
        image_height = cell_height - LABEL_HEIGHT

        selected_frames: List[Image.Image] = []
        with Image.open(BytesIO(image_bytes)) as source:
            for index in range(indices[-1] + 1):
                source.seek(index)
                source.load()
                if index in indices:
                    frame = _rgb_frame(source)
                    frame.thumbnail((cell_width, image_height), Image.Resampling.LANCZOS)
                    selected_frames.append(frame)

        cell_width = max(max(frame.width for frame in selected_frames), min(cell_width, 180))
        image_height = max(frame.height for frame in selected_frames)
        cell_height = image_height + LABEL_HEIGHT
        sheet = Image.new(
            "RGB",
            (
                columns * cell_width + (columns + 1) * GUTTER,
                HEADER_HEIGHT + rows * cell_height + (rows + 1) * GUTTER,
            ),
            "#e5e7eb",
        )
        draw = ImageDraw.Draw(sheet)
        draw.text((GUTTER, 4), "Animated image: ONE source, sampled frames", fill="black")
        draw.text((GUTTER, 19), "System labels; left-to-right, then top-to-bottom.", fill="black")
        for position, (index, frame) in enumerate(zip(indices, selected_frames, strict=True)):
            x = GUTTER + position % columns * (cell_width + GUTTER)
            y = HEADER_HEIGHT + GUTTER + position // columns * (cell_height + GUTTER)
            draw.rectangle((x, y, x + cell_width - 1, y + cell_height - 1), fill="white")
            sheet.paste(frame, (x + (cell_width - frame.width) // 2, y))
            label = f"{position + 1} | F{index + 1} | t={timestamps[index] / 1000:.2f}s"
            draw.text((x + 3, y + image_height + 5), label, fill="black")

        output = BytesIO()
        metadata = PngInfo()
        metadata.add_text(STORYBOARD_METADATA_KEY, STORYBOARD_METADATA_VALUE)
        sheet.save(output, format="PNG", pnginfo=metadata)
        return AnimationStoryboard(
            png_bytes=output.getvalue(),
            frame_indices=tuple(indices),
            timestamps_ms=tuple(timestamps[index] for index in indices),
            duration_ms=duration_ms,
            source_frame_count=len(signatures),
        )
    except (Image.DecompressionBombError, UnidentifiedImageError, OSError, EOFError, SyntaxError) as exc:
        raise ValueError("Invalid or unsupported animation image") from exc


def normalize_image_for_storage(
    image_bytes: bytes,
    *,
    build_storyboard: bool = True,
    max_storyboard_frames: int = MAX_STORYBOARD_FRAMES,
) -> NormalizedImage:
    """Safely normalize any inbound image (including MPO and GIF) for storage & vision."""
    if not isinstance(image_bytes, bytes) or not image_bytes:
        raise ValueError("Image bytes must be non-empty bytes")
    if len(image_bytes) > MAX_INPUT_BYTES:
        raise ValueError("Image exceeds 16 MiB limit")

    sha256 = hashlib.sha256(image_bytes).hexdigest()

    try:
        with Image.open(BytesIO(image_bytes)) as img:
            source_format = str(img.format or "").upper()
            width, height = img.size
            is_animated = bool(
                source_format in {"GIF", "WEBP", "PNG"} and getattr(img, "is_animated", False)
            )
            max_pixels = MAX_SOURCE_PIXELS if is_animated else MAX_STATIC_SOURCE_PIXELS
            if width * height <= 0 or width * height > max_pixels:
                raise ValueError("Image pixel dimensions exceed safety limit")
            n_frames = int(getattr(img, "n_frames", 1) or 1)
            if not is_animated:
                n_frames = 1

            # Handle MPO (iOS / QQ multi-picture JPEG) -> clean RGB PNG.
            if source_format == "MPO":
                img.seek(0)
                transposed = ImageOps.exif_transpose(img)
                rgb = _rgb_frame(transposed)
                buf = BytesIO()
                rgb.save(buf, format="PNG")
                clean_png = buf.getvalue()
                if max(rgb.width, rgb.height) <= MAX_VISION_SIDE and len(clean_png) <= MAX_VISION_BYTES:
                    v_bytes, v_mime, vw, vh = clean_png, "image/png", rgb.width, rgb.height
                else:
                    v_bytes, v_mime, vw, vh = _encode_vision_bounded(rgb)
                return NormalizedImage(
                    raw_bytes=image_bytes,
                    storage_bytes=clean_png,
                    vision_bytes=v_bytes,
                    mime_type="image/png",
                    vision_mime_type=v_mime,
                    source_format="MPO",
                    width=rgb.width,
                    height=rgb.height,
                    animated=False,
                    frame_count=1,
                    sha256=sha256,
                    storyboard=None,
                    vision_width=vw,
                    vision_height=vh,
                )

            # Handle GIF (static or animated) -> clean PNG for storage; storyboard for vision if animated.
            if source_format == "GIF":
                img.seek(0)
                first_rgb = _rgb_frame(img)
                snap_buf = BytesIO()
                first_rgb.save(snap_buf, format="PNG")
                snapshot_png = snap_buf.getvalue()

                storyboard: Optional[AnimationStoryboard] = None
                if is_animated and build_storyboard:
                    try:
                        storyboard = build_animation_storyboard(
                            image_bytes,
                            max_frames=max_storyboard_frames,
                            max_side=min(MAX_STORYBOARD_SIDE, MAX_VISION_SIDE),
                        )
                    except ValueError as exc:
                        logger.warning("Animated GIF storyboard failed (%s); falling back to frame-0 PNG", exc)
                        storyboard = None

                if storyboard is not None:
                    with Image.open(BytesIO(storyboard.png_bytes)) as sb_im:
                        sb_w, sb_h = sb_im.size
                        if max(sb_w, sb_h) <= MAX_VISION_SIDE and len(storyboard.png_bytes) <= MAX_VISION_BYTES:
                            vision_bytes, vision_mime, vw, vh = storyboard.png_bytes, "image/png", sb_w, sb_h
                        else:
                            sb_meta = PngInfo()
                            sb_meta.add_text(STORYBOARD_METADATA_KEY, STORYBOARD_METADATA_VALUE)
                            vision_bytes, vision_mime, vw, vh = _encode_vision_bounded(
                                sb_im, allow_png_if_smaller=True, pnginfo=sb_meta
                            )
                elif max(first_rgb.width, first_rgb.height) <= MAX_VISION_SIDE and len(snapshot_png) <= MAX_VISION_BYTES:
                    vision_bytes, vision_mime, vw, vh = snapshot_png, "image/png", first_rgb.width, first_rgb.height
                else:
                    vision_bytes, vision_mime, vw, vh = _encode_vision_bounded(first_rgb)

                return NormalizedImage(
                    raw_bytes=image_bytes,
                    storage_bytes=snapshot_png,
                    vision_bytes=vision_bytes,
                    mime_type="image/png",
                    vision_mime_type=vision_mime,
                    source_format="GIF",
                    width=width,
                    height=height,
                    animated=is_animated and storyboard is not None or (is_animated and n_frames > 1),
                    frame_count=storyboard.source_frame_count if storyboard is not None else n_frames,
                    sha256=sha256,
                    storyboard=storyboard,
                    vision_width=vw,
                    vision_height=vh,
                )

            # Handle animated WEBP / APNG.
            if is_animated:
                img.seek(0)
                first_rgb = _rgb_frame(img)
                snap_buf = BytesIO()
                first_rgb.save(snap_buf, format="PNG")
                snapshot_png = snap_buf.getvalue()

                storyboard = None
                if build_storyboard:
                    try:
                        storyboard = build_animation_storyboard(
                            image_bytes,
                            max_frames=max_storyboard_frames,
                            max_side=min(MAX_STORYBOARD_SIDE, MAX_VISION_SIDE),
                        )
                    except ValueError as exc:
                        logger.warning("Animated %s storyboard failed (%s); falling back to frame-0 PNG", source_format, exc)
                        storyboard = None

                if storyboard is not None:
                    with Image.open(BytesIO(storyboard.png_bytes)) as sb_im:
                        sb_w, sb_h = sb_im.size
                        if max(sb_w, sb_h) <= MAX_VISION_SIDE and len(storyboard.png_bytes) <= MAX_VISION_BYTES:
                            vision_bytes, vision_mime, vw, vh = storyboard.png_bytes, "image/png", sb_w, sb_h
                        else:
                            sb_meta = PngInfo()
                            sb_meta.add_text(STORYBOARD_METADATA_KEY, STORYBOARD_METADATA_VALUE)
                            vision_bytes, vision_mime, vw, vh = _encode_vision_bounded(
                                sb_im, allow_png_if_smaller=True, pnginfo=sb_meta
                            )
                elif max(first_rgb.width, first_rgb.height) <= MAX_VISION_SIDE and len(snapshot_png) <= MAX_VISION_BYTES:
                    vision_bytes, vision_mime, vw, vh = snapshot_png, "image/png", first_rgb.width, first_rgb.height
                else:
                    vision_bytes, vision_mime, vw, vh = _encode_vision_bounded(first_rgb)

                return NormalizedImage(
                    raw_bytes=image_bytes,
                    storage_bytes=snapshot_png,
                    vision_bytes=vision_bytes,
                    mime_type="image/png",
                    vision_mime_type=vision_mime,
                    source_format=source_format,
                    width=width,
                    height=height,
                    animated=True,
                    frame_count=storyboard.source_frame_count if storyboard is not None else n_frames,
                    sha256=sha256,
                    storyboard=storyboard,
                    vision_width=vw,
                    vision_height=vh,
                )

            # Standard static images (JPEG / PNG / WEBP): keep byte-identical within vision bounds;
            # downscale/compress vision_bytes when oversized (>1280px or >256KiB) while preserving storage_bytes!
            if source_format in {"JPEG", "PNG", "WEBP"}:
                mime_map = {"JPEG": "image/jpeg", "PNG": "image/png", "WEBP": "image/webp"}
                mime = mime_map[source_format]
                if max(width, height) <= MAX_VISION_SIDE and len(image_bytes) <= MAX_VISION_BYTES:
                    return NormalizedImage(
                        raw_bytes=image_bytes,
                        storage_bytes=image_bytes,
                        vision_bytes=image_bytes,
                        mime_type=mime,
                        vision_mime_type=mime,
                        source_format=source_format,
                        width=width,
                        height=height,
                        animated=False,
                        frame_count=1,
                        sha256=sha256,
                        storyboard=None,
                        vision_width=width,
                        vision_height=height,
                    )
                transposed = ImageOps.exif_transpose(img)
                v_bytes, v_mime, vw, vh = _encode_vision_bounded(
                    transposed,
                    allow_png_if_smaller=(source_format == "PNG"),
                )
                return NormalizedImage(
                    raw_bytes=image_bytes,
                    storage_bytes=image_bytes,
                    vision_bytes=v_bytes,
                    mime_type=mime,
                    vision_mime_type=v_mime,
                    source_format=source_format,
                    width=width,
                    height=height,
                    animated=False,
                    frame_count=1,
                    sha256=sha256,
                    storyboard=None,
                    vision_width=vw,
                    vision_height=vh,
                )

            # Other rare static formats (BMP, TIFF, ICO, etc.): normalize to clean RGB PNG.
            rgb = _rgb_frame(ImageOps.exif_transpose(img))
            buf = BytesIO()
            rgb.save(buf, format="PNG")
            clean_png = buf.getvalue()
            if max(rgb.width, rgb.height) <= MAX_VISION_SIDE and len(clean_png) <= MAX_VISION_BYTES:
                v_bytes, v_mime, vw, vh = clean_png, "image/png", rgb.width, rgb.height
            else:
                v_bytes, v_mime, vw, vh = _encode_vision_bounded(rgb)
            return NormalizedImage(
                raw_bytes=image_bytes,
                storage_bytes=clean_png,
                vision_bytes=v_bytes,
                mime_type="image/png",
                vision_mime_type=v_mime,
                source_format=source_format or "UNKNOWN",
                width=rgb.width,
                height=rgb.height,
                animated=False,
                frame_count=1,
                sha256=sha256,
                storyboard=None,
                vision_width=vw,
                vision_height=vh,
            )
    except (Image.DecompressionBombError, UnidentifiedImageError, OSError, EOFError, SyntaxError) as exc:
        raise ValueError(f"Unsupported or corrupt image data: {type(exc).__name__}") from exc


def _decode_base64_bounded(encoded: str, max_bytes: int = MAX_INPUT_BYTES) -> Optional[bytes]:
    text = str(encoded or "").strip()
    if text.startswith("base64://"):
        text = text[len("base64://") :]
    if not text or len(text) > 4 * ((max_bytes + 2) // 3) + 16:
        return None
    try:
        raw = base64.b64decode(text, validate=False)
    except (ValueError, binascii.Error):
        return None
    if not raw or len(raw) > max_bytes:
        return None
    return raw


def _read_local_file_bounded(file_ref: str, max_bytes: int = MAX_INPUT_BYTES) -> Optional[bytes]:
    text = str(file_ref or "").strip()
    if not text:
        return None
    if text.lower().startswith("file://"):
        parsed = urlsplit(text)
        local_path_str = unquote(parsed.path or "")
        if len(local_path_str) >= 3 and local_path_str[0] == "/" and local_path_str[2] == ":":
            local_path_str = local_path_str[1:]
        path = Path(local_path_str)
    else:
        path = Path(text)
    try:
        if not path.is_file():
            return None
        size = path.stat().st_size
        if size <= 0 or size > max_bytes:
            return None
        return path.read_bytes()
    except OSError:
        return None


class MediaResolver:
    """Bounded resolver for QQ image/sticker/audio payloads with ``get_image`` RPC fallback."""

    def __init__(
        self,
        *,
        get_image_fn: Optional[Callable[[str], Awaitable[Optional[Mapping[str, Any]]]]] = None,
        http_downloader: Optional[Callable[[str, int], Awaitable[Optional[bytes]]]] = None,
        max_bytes: int = MAX_INPUT_BYTES,
        timeout_sec: float = DEFAULT_DOWNLOAD_TIMEOUT_SEC,
        allow_local_files: bool = True,
        log: Optional[logging.Logger] = None,
    ) -> None:
        self._get_image_fn = get_image_fn
        self._http_downloader = http_downloader
        self._max_bytes = max_bytes
        self._timeout_sec = timeout_sec
        self._allow_local_files = allow_local_files
        self._logger = log or logger

    async def resolve_image_bytes(self, segment_data: Mapping[str, Any]) -> Optional[bytes]:
        """Resolve raw image bytes in priority order with ``get_image`` RPC fallback."""
        raw = await self._resolve_direct(segment_data)
        if raw is not None:
            return raw

        file_id = str(segment_data.get("file") or "").strip()
        if file_id and self._get_image_fn is not None:
            try:
                refreshed = await self._get_image_fn(file_id)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._logger.warning("get_image fallback failed: %s", type(exc).__name__)
                refreshed = None
            if isinstance(refreshed, Mapping):
                return await self._resolve_direct(refreshed)

        return None

    async def resolve_url_bytes(self, url: str) -> Optional[bytes]:
        """Download bytes directly from an HTTP(S) URL with strict byte/timeout bounds."""
        cleaned = str(url or "").strip()
        if not cleaned.lower().startswith(("http://", "https://")):
            return None
        return await self._download_http(cleaned)

    async def _resolve_direct(self, data: Mapping[str, Any]) -> Optional[bytes]:
        if b64_field := data.get("base64"):
            decoded = _decode_base64_bounded(str(b64_field), self._max_bytes)
            if decoded is not None:
                return decoded

        for key in ("file", "url"):
            val = str(data.get(key) or "").strip()
            if val.startswith("base64://"):
                decoded = _decode_base64_bounded(val, self._max_bytes)
                if decoded is not None:
                    return decoded

        if self._allow_local_files:
            for key in ("path", "file"):
                val = str(data.get(key) or "").strip()
                if val and not val.lower().startswith(("http://", "https://", "base64://")):
                    local_bytes = await asyncio.to_thread(_read_local_file_bounded, val, self._max_bytes)
                    if local_bytes is not None:
                        return local_bytes

        for key in ("url", "file"):
            val = str(data.get(key) or "").strip()
            if val.lower().startswith(("http://", "https://")):
                downloaded = await self._download_http(val)
                if downloaded is not None:
                    return downloaded

        return None

    async def _download_http(self, url: str) -> Optional[bytes]:
        stats = _MEDIA_DOWNLOAD_STATS.get()
        t0 = time.perf_counter()

        def _record_stats(err: Optional[str] = None) -> None:
            if stats is None:
                return
            stats["download_ms"] = round(
                float(stats.get("download_ms") or 0.0) + (time.perf_counter() - t0) * 1000.0,
                2,
            )
            if err and not stats.get("download_error"):
                stats["download_error"] = err

        if self._http_downloader is not None:
            try:
                data = await self._http_downloader(url, self._max_bytes)
                if data is not None and 0 < len(data) <= self._max_bytes:
                    _record_stats()
                    return data
                _record_stats("empty_or_oversized")
                return None
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._logger.warning("Injected HTTP media download failed: %s", type(exc).__name__)
                _record_stats(f"{type(exc).__name__}: {str(exc)[:100]}".strip(": "))
                return None

        if not AIOHTTP_AVAILABLE or aiohttp is None:
            self._logger.warning("aiohttp unavailable; cannot download remote media")
            _record_stats("aiohttp_unavailable")
            return None

        try:
            timeout = aiohttp.ClientTimeout(total=self._timeout_sec)
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.get(url) as response:
                    if response.status != 200:
                        self._logger.warning("Media download returned HTTP %s", response.status)
                        _record_stats(f"HTTP {response.status}")
                        return None
                    if response.content_length is not None and response.content_length > self._max_bytes:
                        self._logger.warning("Media download exceeds %d byte limit", self._max_bytes)
                        _record_stats("exceeds_max_bytes")
                        return None
                    buf = bytearray()
                    async for chunk in response.content.iter_chunked(65536):
                        buf.extend(chunk)
                        if len(buf) > self._max_bytes:
                            self._logger.warning("Media download stream exceeded %d byte limit", self._max_bytes)
                            _record_stats("stream_exceeds_max_bytes")
                            return None
                    _record_stats()
                    return bytes(buf) if buf else None
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._logger.warning("Media HTTP download error: %s", type(exc).__name__)
            _record_stats(f"{type(exc).__name__}: {str(exc)[:100]}".strip(": "))
            return None
