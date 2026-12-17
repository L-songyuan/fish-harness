"""Non-intrusive, pull-based GitHub Releases update checker for FishHarness.

Privacy & Safety Invariants:
- Pull-only HTTP GET to GitHub Releases API (zero QQ / OneBot messages).
- Zero telemetry: sends ONLY ``User-Agent: FishHarness/<version>``,
  ``Accept: application/vnd.github+json``, and optional ``If-None-Match`` ETag.
  NEVER transmits QQ IDs, install IDs, hostnames, or user data.
- Fully resilient offline: all network/IO failures are swallowed at DEBUG level
  and never block startup or foreground chat turns.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel

logger = logging.getLogger("fish_harness.update_checker")

DEFAULT_UPDATE_REPO = "bianwuqiong/fish-harness"
GITHUB_API_BASE = "https://api.github.com"
DEFAULT_TIMEOUT_S = 8.0
STARTUP_CHECK_DELAY_S = 5.0
MIN_INTERVAL_S = 60.0
MAX_RELEASE_NOTES_CHARS = 1200

UPGRADE_COMMAND_GIT = "git pull && pip install -e ."
UPGRADE_COMMAND_DOCKER = "docker compose pull && docker compose up -d"

_SEMVER_RE = re.compile(
    r"^[vV]?(\d+)\.(\d+)(?:\.(\d+))?(?:-([0-9A-Za-z.-]+))?(?:\+[0-9A-Za-z.-]+)?$"
)
_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def parse_semver(raw: str | None) -> tuple[int, int, int, str] | None:
    """Parse a semantic version string into ``(major, minor, patch, prerelease)``.

    Examples:
        ``parse_semver("v0.2.1") -> (0, 2, 1, "")``
        ``parse_semver("0.3.0-rc.1") -> (0, 3, 0, "rc.1")``
    """
    text = str(raw or "").strip()
    if not text:
        return None
    match = _SEMVER_RE.match(text)
    if not match:
        return None
    major = int(match.group(1))
    minor = int(match.group(2))
    patch = int(match.group(3) or 0)
    prerelease = str(match.group(4) or "")
    return (major, minor, patch, prerelease)


def normalize_version(raw: str | None) -> str:
    """Normalize a semver string by stripping whitespace and optional leading ``v``."""
    text = str(raw or "").strip()
    parsed = parse_semver(text)
    if parsed is None:
        return text.lstrip("vV")
    major, minor, patch, pre = parsed
    base = f"{major}.{minor}.{patch}"
    return f"{base}-{pre}" if pre else base


def is_newer_version(latest: str | None, current: str | None) -> bool:
    """Return True iff ``latest`` is a strictly newer *stable* semver than ``current``.

    Drafts, prereleases (non-empty prerelease suffix), invalid strings, equal
    versions, and downgrades always return False.
    """
    p_latest = parse_semver(latest)
    p_current = parse_semver(current)
    if p_latest is None or p_current is None:
        return False
    # Never advertise prereleases as available updates.
    if p_latest[3]:
        return False
    latest_core = p_latest[:3]
    current_core = p_current[:3]
    if latest_core > current_core:
        return True
    if latest_core < current_core:
        return False
    # Same major.minor.patch: stable release supersedes a local prerelease build.
    return bool(p_current[3])


def _truncate_notes(raw_notes: str | None, *, max_chars: int = MAX_RELEASE_NOTES_CHARS) -> str:
    text = str(raw_notes or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return ""
    if len(text) <= max_chars:
        return text
    cutoff = max(1, max_chars - 3)
    sliced = text[:cutoff].rstrip()
    # Try to avoid cutting in the middle of the last line/word when near the boundary.
    last_nl = sliced.rfind("\n")
    if last_nl >= int(cutoff * 0.75):
        sliced = sliced[:last_nl].rstrip()
    return f"{sliced}..."


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically persist JSON state to ``path`` using temp file + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(raw)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)


class UpdateStatus(BaseModel):
    """Snapshot of the latest GitHub Releases update check state."""

    enabled: bool = True
    repo: str = DEFAULT_UPDATE_REPO
    current_version: str = "0.2.0"
    latest_version: str = ""
    update_available: bool = False
    dismissed: bool = False
    dismissed_version: str = ""
    release_name: str = ""
    release_url: str = ""
    release_notes: str = ""
    published_at: str = ""
    last_checked_at: str | None = None
    last_error: str | None = None
    checked_from_cache: bool = False
    upgrade_command_git: str = UPGRADE_COMMAND_GIT
    upgrade_command_docker: str = UPGRADE_COMMAND_DOCKER

    def to_api_dict(self) -> dict[str, Any]:
        return self.model_dump()

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "current_version": self.current_version,
            "latest_version": self.latest_version,
            "update_available": self.update_available,
            "dismissed": self.dismissed,
            "release_url": self.release_url,
            "last_checked_at": self.last_checked_at,
        }


class UpdateChecker:
    """Pull-based GitHub Releases checker with ETag caching and atomic local state."""

    def __init__(
        self,
        *,
        data_dir: str | Path,
        current_version: str | None = None,
        enabled: bool = True,
        interval_hours: float = 12.0,
        repo: str = DEFAULT_UPDATE_REPO,
        proxy: str = "",
        timeout_s: float = DEFAULT_TIMEOUT_S,
        startup_delay_s: float = STARTUP_CHECK_DELAY_S,
        api_base: str = GITHUB_API_BASE,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if current_version is None:
            from fish_harness import __version__ as pkg_version

            current_version = pkg_version

        self.data_dir = Path(data_dir)
        self.state_path = self.data_dir / "update_state.json"
        self.current_version = normalize_version(current_version)
        self.enabled = bool(enabled)
        self.interval_hours = max(0.0, float(interval_hours))
        self.repo = str(repo or DEFAULT_UPDATE_REPO).strip()
        self.proxy = str(proxy or "").strip()
        self.timeout_s = max(1.0, float(timeout_s))
        self.startup_delay_s = max(0.0, float(startup_delay_s))
        self.api_base = str(api_base or GITHUB_API_BASE).rstrip("/")
        self._transport = transport

        self._etag: str = ""
        self._last_checked_at: str | None = None
        self._latest_version: str = ""
        self._release_name: str = ""
        self._release_url: str = ""
        self._release_notes: str = ""
        self._published_at: str = ""
        self._dismissed_version: str = ""
        self._last_error: str | None = None
        self._checked_from_cache: bool = False
        self._logged_update_version: str = ""

        self._lock = asyncio.Lock()
        self._stop_event: asyncio.Event | None = None
        self._task: asyncio.Task[None] | None = None

        self._load_state()

    def _load_state(self) -> None:
        if not self.state_path.is_file():
            return
        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.debug("Ignoring unreadable update state at %s: %s", self.state_path, exc)
            return
        if not isinstance(raw, dict):
            return
        self._etag = str(raw.get("etag") or "").strip()
        last_checked = raw.get("last_checked_at")
        self._last_checked_at = str(last_checked).strip() if last_checked else None
        raw_latest = str(raw.get("latest_version") or "").strip()
        self._latest_version = normalize_version(raw_latest) if raw_latest else ""
        self._release_name = str(raw.get("release_name") or "").strip()
        self._release_url = str(raw.get("release_url") or "").strip()
        self._release_notes = _truncate_notes(str(raw.get("release_notes") or ""))
        self._published_at = str(raw.get("published_at") or "").strip()
        raw_dismissed = str(raw.get("dismissed_version") or "").strip()
        self._dismissed_version = normalize_version(raw_dismissed) if raw_dismissed else ""

    def _save_state(self) -> None:
        payload = {
            "etag": self._etag,
            "last_checked_at": self._last_checked_at,
            "latest_version": self._latest_version,
            "release_name": self._release_name,
            "release_url": self._release_url,
            "release_notes": self._release_notes,
            "published_at": self._published_at,
            "dismissed_version": self._dismissed_version,
        }
        try:
            _atomic_write_json(self.state_path, payload)
        except OSError as exc:
            logger.debug("Failed to persist update state to %s: %s", self.state_path, exc)

    def _build_status(self) -> UpdateStatus:
        update_available = is_newer_version(self._latest_version, self.current_version)
        dismissed = False
        if update_available and self._dismissed_version and self._latest_version:
            dismissed = (
                self._dismissed_version == self._latest_version
                or is_newer_version(self._dismissed_version, self._latest_version)
            )
        return UpdateStatus(
            enabled=self.enabled,
            repo=self.repo,
            current_version=self.current_version,
            latest_version=self._latest_version,
            update_available=update_available,
            dismissed=dismissed,
            dismissed_version=self._dismissed_version,
            release_name=self._release_name,
            release_url=self._release_url,
            release_notes=self._release_notes,
            published_at=self._published_at,
            last_checked_at=self._last_checked_at,
            last_error=self._last_error,
            checked_from_cache=self._checked_from_cache,
            upgrade_command_git=UPGRADE_COMMAND_GIT,
            upgrade_command_docker=UPGRADE_COMMAND_DOCKER,
        )

    def get_status(self) -> UpdateStatus:
        """Return the current cached update status without performing network I/O."""
        return self._build_status()

    def dismiss_version(self, version: str | None = None) -> UpdateStatus:
        """Persist ``dismissed_version`` so the GUI banner stays hidden until a newer release."""
        target = normalize_version(version) if version and str(version).strip() else self._latest_version
        if target:
            self._dismissed_version = target
            self._save_state()
        return self._build_status()

    def _maybe_log_available(self, status: UpdateStatus) -> None:
        if (
            status.update_available
            and status.latest_version
            and status.latest_version != self._logged_update_version
        ):
            self._logged_update_version = status.latest_version
            logger.info(
                "New FishHarness release available: v%s (current v%s) — %s",
                status.latest_version,
                status.current_version,
                status.release_url or f"https://github.com/{self.repo}/releases",
            )

    def _release_api_url(self) -> str:
        return f"{self.api_base}/repos/{self.repo}/releases/latest"

    async def check_now(self, *, force: bool = False) -> UpdateStatus:
        """Query GitHub Releases API once with ETag support; never raises on error."""
        async with self._lock:
            if not self.enabled and not force:
                return self._build_status()

            if not _REPO_RE.match(self.repo):
                self._last_error = "invalid_repo"
                logger.debug("Skipping update check: invalid repo format %r", self.repo)
                return self._build_status()

            headers: dict[str, str] = {
                "User-Agent": f"FishHarness/{self.current_version}",
                "Accept": "application/vnd.github+json",
            }
            if self._etag and self._latest_version:
                headers["If-None-Match"] = self._etag

            client_kwargs: dict[str, Any] = {
                "timeout": httpx.Timeout(self.timeout_s),
                "follow_redirects": True,
            }
            if self._transport is not None:
                client_kwargs["transport"] = self._transport
                client_kwargs["trust_env"] = False
            elif self.proxy:
                client_kwargs["proxy"] = self.proxy
                client_kwargs["trust_env"] = False
            else:
                client_kwargs["trust_env"] = True

            url = self._release_api_url()
            try:
                async with httpx.AsyncClient(**client_kwargs) as client:
                    resp = await client.get(url, headers=headers)
            except Exception as exc:
                self._last_error = f"network_error:{type(exc).__name__}"
                self._checked_from_cache = False
                logger.debug("Update check skipped due to network error (%s): %s", type(exc).__name__, exc)
                return self._build_status()

            now_iso = _utc_now_iso()

            if resp.status_code == 304:
                self._last_checked_at = now_iso
                self._last_error = None
                self._checked_from_cache = True
                self._save_state()
                status = self._build_status()
                self._maybe_log_available(status)
                return status

            if resp.status_code != 200:
                self._last_checked_at = now_iso
                self._last_error = f"http_{resp.status_code}"
                self._checked_from_cache = False
                logger.debug("Update check received HTTP %s from %s", resp.status_code, url)
                self._save_state()
                return self._build_status()

            try:
                data = resp.json()
            except Exception as exc:
                self._last_error = f"invalid_json:{type(exc).__name__}"
                self._checked_from_cache = False
                logger.debug("Update check received non-JSON body: %s", exc)
                return self._build_status()

            if not isinstance(data, dict):
                self._last_error = "invalid_payload"
                self._checked_from_cache = False
                return self._build_status()

            etag = str(resp.headers.get("etag") or "").strip()
            tag_name = str(data.get("tag_name") or "").strip()
            is_draft = bool(data.get("draft", False))
            is_prerelease = bool(data.get("prerelease", False))
            parsed_tag = parse_semver(tag_name)

            self._last_checked_at = now_iso
            self._last_error = None
            self._checked_from_cache = False

            if is_draft or is_prerelease or parsed_tag is None or bool(parsed_tag[3]):
                logger.debug(
                    "Ignoring non-stable release payload (tag=%r draft=%s prerelease=%s)",
                    tag_name,
                    is_draft,
                    is_prerelease,
                )
                self._save_state()
                return self._build_status()

            if etag:
                self._etag = etag
            self._latest_version = normalize_version(tag_name)
            self._release_name = str(data.get("name") or tag_name).strip()
            self._release_url = str(
                data.get("html_url") or f"https://github.com/{self.repo}/releases/tag/{tag_name}"
            ).strip()
            self._release_notes = _truncate_notes(str(data.get("body") or ""))
            self._published_at = str(data.get("published_at") or "").strip()
            self._save_state()

            status = self._build_status()
            self._maybe_log_available(status)
            return status

    def start(self) -> None:
        """Start the non-blocking background update polling loop (no-op if disabled)."""
        if not self.enabled:
            return
        if self._task is not None and not self._task.done():
            return
        self._stop_event = asyncio.Event()
        self._task = asyncio.create_task(self._run_loop(), name="fish_harness.update_checker")

    async def stop(self) -> None:
        """Cancel and await the background update loop cleanly."""
        if self._stop_event is not None:
            self._stop_event.set()
        task = self._task
        self._task = None
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task

    async def _run_loop(self) -> None:
        assert self._stop_event is not None
        stop_event = self._stop_event
        if self.startup_delay_s > 0:
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=self.startup_delay_s)
                return
            except asyncio.TimeoutError:
                pass

        interval_s = max(MIN_INTERVAL_S, self.interval_hours * 3600.0)
        while not stop_event.is_set():
            try:
                await self.check_now(force=False)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.debug("Unexpected error in update checker background loop: %s", exc)
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=interval_s)
                return
            except asyncio.TimeoutError:
                continue


__all__ = [
    "DEFAULT_UPDATE_REPO",
    "UPGRADE_COMMAND_DOCKER",
    "UPGRADE_COMMAND_GIT",
    "UpdateChecker",
    "UpdateStatus",
    "is_newer_version",
    "normalize_version",
    "parse_semver",
]
