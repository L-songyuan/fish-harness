"""Isolated local Chromium/Edge CDP browser bridge for search and JS page rendering.

Zero external sidecar or browser extension required:
- Launches a dedicated, ephemeral-tab headless Chromium/Edge instance with an
  isolated ``--user-data-dir`` (never reading user profiles, cookies, or history).
- Uses stdlib ``subprocess`` + ``httpx`` + ``websockets`` (all existing deps).
- Enforces SSRF public-URL + subresource limits via CDP ``Fetch.requestPaused``.
"""

from __future__ import annotations

import asyncio
import atexit
import base64
import contextlib
import json
import logging
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Awaitable, Callable
from urllib.parse import parse_qs, quote, urlsplit

import httpx
import websockets

from .builtin_web import (
    SSRFBlockedError,
    SearchBackendError,
    resolve_and_validate_host,
    validate_public_url,
)

logger = logging.getLogger("fish_harness.tools.browser_bridge")

EDGE_BROWSER_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36 Edg/131.0.0.0"
)
MAX_RENDER_SUBRESOURCES = 64

_BING_CHALLENGE_MARKERS = (
    "solve the puzzle",
    "verify you are human",
    "are you a robot",
    "one last step",
)
_RENDER_CHALLENGE_MARKERS = (
    "just a moment",
    "verify you are human",
    "enable cookies",
)

_BING_EXTRACT_JS = r"""(() => {
    const out = [];
    for (const li of document.querySelectorAll('li.b_algo')) {
        const h2a = li.querySelector('h2 a');
        const a = h2a || li.querySelector('a.tilk');
        if (!a) continue;
        const h2 = li.querySelector('h2');
        const title = ((h2 && h2.innerText) || (a && a.innerText) || '').trim();
        const snipEl = li.querySelector('.b_caption p, .b_lineclamp2, .b_algoSlug, p');
        const snippet = snipEl ? (snipEl.innerText || '').trim().slice(0, 320) : '';
        const href = a.href || '';
        if (title && href) {
            out.push({ title, url: href, snippet });
        }
    }
    const bodyText = ((document.body && document.body.innerText) || '').slice(0, 1200);
    return {
        title: document.title || '',
        finalUrl: location.href || '',
        count: out.length,
        items: out,
        bodyText,
    };
})()"""

_RENDER_EXTRACT_JS = r"""(() => {
    const title = (document.title || '').trim();
    const finalUrl = location.href || '';
    const text = (document.body && document.body.innerText) ? document.body.innerText : '';
    const links = [];
    const seen = new Set();
    for (const a of document.querySelectorAll('a[href]')) {
        const href = (a.href || '').trim();
        if (!href || (!href.startsWith('http://') && !href.startsWith('https://'))) continue;
        if (seen.has(href)) continue;
        seen.add(href);
        links.push(href);
        if (links.length >= 24) break;
    }
    return {
        title,
        finalUrl,
        readyState: document.readyState || '',
        text,
        links,
    };
})()"""


def find_local_browser_executable(configured_path: str = "") -> Path | None:
    """Locate Microsoft Edge or Chrome executable cleanly across Windows/macOS/Linux."""
    explicit = str(configured_path or "").strip()
    if explicit:
        candidate = Path(explicit).expanduser()
        return candidate if candidate.is_file() else None

    candidates: list[Path] = []
    if sys.platform == "win32":
        roots = [
            os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
            os.environ.get("ProgramFiles", r"C:\Program Files"),
            os.environ.get("LocalAppData", ""),
        ]
        for root in roots:
            if not root:
                continue
            candidates.append(Path(root) / "Microsoft" / "Edge" / "Application" / "msedge.exe")
        for root in roots:
            if not root:
                continue
            candidates.append(Path(root) / "Google" / "Chrome" / "Application" / "chrome.exe")
    elif sys.platform == "darwin":
        candidates.extend(
            [
                Path("/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge"),
                Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
            ]
        )
    else:
        for cmd in ("microsoft-edge", "microsoft-edge-stable", "google-chrome", "chromium", "chromium-browser"):
            found = shutil.which(cmd)
            if found:
                return Path(found)

    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def unwrap_bing_url(url: str) -> str:
    """Decode Bing ``/ck/a?...&u=a1<urlsafe_b64>`` tracking redirects to real public URLs."""
    raw = str(url or "").strip()
    if not raw:
        return ""
    parts = urlsplit(raw)
    host = (parts.hostname or "").lower()
    if (host == "bing.com" or host.endswith(".bing.com")) and parts.path.startswith("/ck/a"):
        u_vals = parse_qs(parts.query).get("u")
        if u_vals and u_vals[0].startswith("a1"):
            b64_payload = u_vals[0][2:]
            b64_payload += "=" * (-len(b64_payload) % 4)
            try:
                decoded = base64.urlsafe_b64decode(b64_payload).decode("utf-8", errors="ignore").strip()
            except Exception:
                return raw
            if decoded.startswith(("http://", "https://")):
                return decoded
    return raw


def _pick_free_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class _CDPSession:
    """Minimal async Chrome DevTools Protocol client over ``websockets``."""

    def __init__(
        self,
        ws_url: str,
        *,
        on_event: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
    ) -> None:
        self._ws_url = ws_url
        self._on_event = on_event
        self._ws: Any = None
        self._next_id = 0
        self._pending: dict[int, asyncio.Future[dict[str, Any]]] = {}
        self._recv_task: asyncio.Task[None] | None = None
        self._event_tasks: set[asyncio.Task[None]] = set()

    async def __aenter__(self) -> _CDPSession:
        self._ws = await websockets.connect(
            self._ws_url,
            max_size=8 * 1024 * 1024,
            open_timeout=6.0,
        )
        self._recv_task = asyncio.create_task(self._recv_loop(), name="fish_harness.cdp_recv")
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        del exc_type, exc, tb
        if self._recv_task is not None and not self._recv_task.done():
            self._recv_task.cancel()
        for task in list(self._event_tasks):
            if not task.done():
                task.cancel()
        if self._ws is not None:
            with contextlib.suppress(Exception):
                await self._ws.close()
        if self._recv_task is not None:
            with contextlib.suppress(BaseException):
                await self._recv_task
        if self._event_tasks:
            with contextlib.suppress(BaseException):
                await asyncio.gather(*list(self._event_tasks), return_exceptions=True)
        for fut in list(self._pending.values()):
            if not fut.done():
                fut.set_exception(RuntimeError("cdp_session_closed"))
        self._pending.clear()
        self._event_tasks.clear()

    async def _recv_loop(self) -> None:
        assert self._ws is not None
        try:
            async for raw in self._ws:
                try:
                    msg = json.loads(raw)
                except ValueError:
                    continue
                if not isinstance(msg, dict):
                    continue
                msg_id = msg.get("id")
                if isinstance(msg_id, int):
                    fut = self._pending.pop(msg_id, None)
                    if fut is not None and not fut.done():
                        fut.set_result(msg)
                elif "method" in msg and self._on_event is not None:
                    task = asyncio.create_task(self._run_event(msg), name="fish_harness.cdp_event")
                    self._event_tasks.add(task)
                    task.add_done_callback(self._event_tasks.discard)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            for fut in list(self._pending.values()):
                if not fut.done():
                    fut.set_exception(exc)
            self._pending.clear()

    async def _run_event(self, msg: dict[str, Any]) -> None:
        assert self._on_event is not None
        with contextlib.suppress(asyncio.CancelledError):
            try:
                await self._on_event(msg)
            except Exception as exc:
                logger.debug("CDP event handler ignored error: %s", exc)

    async def send(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        timeout: float = 10.0,
    ) -> dict[str, Any]:
        if self._ws is None:
            raise RuntimeError("cdp_not_connected")
        self._next_id += 1
        cid = self._next_id
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        self._pending[cid] = fut
        try:
            await asyncio.wait_for(
                self._ws.send(json.dumps({"id": cid, "method": method, "params": params or {}})),
                timeout=timeout,
            )
            reply = await asyncio.wait_for(fut, timeout=timeout)
        finally:
            self._pending.pop(cid, None)
        if "error" in reply:
            err = reply["error"]
            raise RuntimeError(f"cdp_error:{method}:{err}")
        result = reply.get("result")
        return result if isinstance(result, dict) else {}


class LocalBrowserBridge:
    """Lazy, isolated headless Edge/Chrome CDP bridge for Bing search & JS rendering."""

    def __init__(
        self,
        *,
        profile_dir: Path,
        proxy: str = "",
        executable_path: str = "",
        idle_shutdown_s: float = 180.0,
        max_tabs: int = 2,
    ) -> None:
        self.profile_dir = Path(profile_dir)
        self.proxy = str(proxy or "").strip()
        self.executable_path = str(executable_path or "").strip()
        self.idle_shutdown_s = max(10.0, float(idle_shutdown_s))
        self.max_tabs = max(1, int(max_tabs))

        self._start_lock = asyncio.Lock()
        self._tab_sem = asyncio.Semaphore(self.max_tabs)
        self._proc: subprocess.Popen[bytes] | None = None
        self._port: int | None = None
        self._browser_ws_url: str = ""
        self._active_tabs = 0
        self._last_used_mono = time.monotonic()
        self._reaper_task: asyncio.Task[None] | None = None
        self._atexit_registered = False

    def _register_atexit(self) -> None:
        if not self._atexit_registered:
            atexit.register(self._close_sync)
            self._atexit_registered = True

    def _close_sync(self) -> None:
        proc = self._proc
        self._proc = None
        self._port = None
        self._browser_ws_url = ""
        if proc is None or proc.poll() is not None:
            return
        with contextlib.suppress(Exception):
            proc.terminate()
            proc.wait(timeout=2.5)
        if proc.poll() is None:
            with contextlib.suppress(Exception):
                proc.kill()
                proc.wait(timeout=2.0)

    async def close(self) -> None:
        """Stop the idle reaper and cleanly shut down the isolated browser process."""
        reaper = self._reaper_task
        self._reaper_task = None
        if reaper is not None and not reaper.done():
            reaper.cancel()
            with contextlib.suppress(BaseException):
                await reaper

        ws_url = self._browser_ws_url
        proc = self._proc
        if ws_url and proc is not None and proc.poll() is None:
            with contextlib.suppress(Exception):
                async with _CDPSession(ws_url) as browser_cdp:
                    await browser_cdp.send("Browser.close", timeout=1.5)
                for _ in range(10):
                    if proc.poll() is not None:
                        break
                    await asyncio.sleep(0.1)

        await asyncio.to_thread(self._close_sync)

    async def _idle_reaper_loop(self) -> None:
        interval = min(30.0, max(5.0, self.idle_shutdown_s / 3.0))
        try:
            while self._proc is not None and self._proc.poll() is None:
                await asyncio.sleep(interval)
                if (
                    self._proc is not None
                    and self._proc.poll() is None
                    and self._active_tabs == 0
                    and (time.monotonic() - self._last_used_mono) >= self.idle_shutdown_s
                ):
                    logger.info("Closing idle headless browser bridge after %.1fs", self.idle_shutdown_s)
                    ws_url = self._browser_ws_url
                    proc = self._proc
                    if ws_url and proc is not None and proc.poll() is None:
                        with contextlib.suppress(Exception):
                            async with _CDPSession(ws_url) as browser_cdp:
                                await browser_cdp.send("Browser.close", timeout=1.5)
                            for _ in range(10):
                                if proc.poll() is not None:
                                    break
                                await asyncio.sleep(0.1)
                    await asyncio.to_thread(self._close_sync)
                    break
        except asyncio.CancelledError:
            raise

    async def _ensure_started(self) -> int:
        async with self._start_lock:
            if self._proc is not None and self._proc.poll() is None and self._port is not None:
                return self._port

            # Clean up any exited handle before relaunching.
            if self._proc is not None:
                await asyncio.to_thread(self._close_sync)

            exe = find_local_browser_executable(self.executable_path)
            if exe is None:
                raise SearchBackendError("edge_browser_not_found", cooldown_s=600.0)

            self.profile_dir.mkdir(parents=True, exist_ok=True)
            port = _pick_free_local_port()
            cmd = [
                str(exe),
                "--headless=new",
            ]
            if sys.platform == "win32":
                cmd.append("--do-not-de-elevate")
            cmd.extend(
                [
                    "--remote-debugging-address=127.0.0.1",
                    f"--remote-debugging-port={port}",
                    f"--user-data-dir={self.profile_dir}",
                    "--no-first-run",
                    "--no-default-browser-check",
                    "--disable-extensions",
                    "--disable-sync",
                    "--disable-background-networking",
                    "--disable-component-update",
                    "--disable-gpu",
                    "--lang=zh-CN",
                    f"--user-agent={EDGE_BROWSER_USER_AGENT}",
                ]
            )
            if self.proxy:
                cmd.append(f"--proxy-server={self.proxy}")
            cmd.append("about:blank")

            popen_kwargs: dict[str, Any] = {
                "stdin": subprocess.DEVNULL,
                "stdout": subprocess.DEVNULL,
                "stderr": subprocess.DEVNULL,
            }
            if sys.platform == "win32":
                popen_kwargs["creationflags"] = 0x08000000  # CREATE_NO_WINDOW

            self._register_atexit()
            self._proc = subprocess.Popen(cmd, **popen_kwargs)
            self._port = port
            self._browser_ws_url = ""

            deadline = time.monotonic() + 8.0
            async with httpx.AsyncClient(trust_env=False, timeout=2.0) as client:
                while time.monotonic() < deadline:
                    if self._proc.poll() is not None:
                        break
                    try:
                        resp = await client.get(f"http://127.0.0.1:{port}/json/version")
                        if resp.status_code == 200:
                            info = resp.json()
                            self._browser_ws_url = str(info.get("webSocketDebuggerUrl") or "")
                            self._last_used_mono = time.monotonic()
                            if self._reaper_task is None or self._reaper_task.done():
                                self._reaper_task = asyncio.create_task(
                                    self._idle_reaper_loop(),
                                    name="fish_harness.browser_reaper",
                                )
                            logger.info(
                                "LocalBrowserBridge started (%s) on 127.0.0.1:%d",
                                info.get("Browser") or exe.name,
                                port,
                            )
                            return port
                    except Exception:
                        await asyncio.sleep(0.15)

            await asyncio.to_thread(self._close_sync)
            raise SearchBackendError("edge_cdp_start_failed", cooldown_s=60.0)

    async def _open_tab(self, port: int) -> tuple[str, str]:
        async with httpx.AsyncClient(trust_env=False, timeout=5.0) as client:
            resp = await client.put(f"http://127.0.0.1:{port}/json/new?about:blank")
            if resp.status_code == 405:
                resp = await client.get(f"http://127.0.0.1:{port}/json/new?about:blank")
            if resp.status_code != 200:
                raise SearchBackendError(f"edge_tab_open_http_{resp.status_code}")
            tab = resp.json()
        tab_id = str(tab.get("id") or "")
        ws_url = str(tab.get("webSocketDebuggerUrl") or "")
        if not tab_id or not ws_url:
            raise SearchBackendError("edge_tab_missing_ws")
        return tab_id, ws_url

    async def _close_tab(self, port: int, tab_id: str) -> None:
        if not tab_id:
            return
        with contextlib.suppress(Exception):
            async with httpx.AsyncClient(trust_env=False, timeout=3.0) as client:
                await client.get(f"http://127.0.0.1:{port}/json/close/{tab_id}")

    async def _deny_downloads(self, cdp: _CDPSession) -> None:
        with contextlib.suppress(Exception):
            await cdp.send("Page.setDownloadBehavior", {"behavior": "deny"}, timeout=2.0)
        with contextlib.suppress(Exception):
            await cdp.send("Browser.setDownloadBehavior", {"behavior": "deny"}, timeout=2.0)

    async def search_bing(
        self,
        query: str,
        max_results: int = 6,
        *,
        timeout_s: float = 15.0,
    ) -> list[dict[str, Any]]:
        """Run a Bing web search in an ephemeral isolated Edge tab and extract organic results."""
        limit = max(1, min(10, int(max_results)))
        target_url = f"https://www.bing.com/search?q={quote(query)}"

        async with self._tab_sem:
            port = await self._ensure_started()
            self._active_tabs += 1
            tab_id = ""
            try:
                tab_id, ws_url = await self._open_tab(port)
                async with _CDPSession(ws_url) as cdp:
                    await self._deny_downloads(cdp)
                    await cdp.send("Page.enable", timeout=5.0)
                    await cdp.send("Page.navigate", {"url": target_url}, timeout=8.0)

                    poll_deadline = time.monotonic() + min(max(timeout_s, 3.0), 10.0)
                    val: dict[str, Any] = {}
                    while time.monotonic() < poll_deadline:
                        await asyncio.sleep(0.25)
                        eval_res = await cdp.send(
                            "Runtime.evaluate",
                            {"expression": _BING_EXTRACT_JS, "returnByValue": True},
                            timeout=6.0,
                        )
                        raw_val = (eval_res.get("result") or {}).get("value")
                        if isinstance(raw_val, dict):
                            val = raw_val
                            if int(val.get("count") or 0) > 0:
                                break
                            body_low = str(val.get("bodyText") or "").lower()
                            if any(marker in body_low for marker in _BING_CHALLENGE_MARKERS):
                                raise SearchBackendError("edge_bot_challenge", cooldown_s=300.0)
            finally:
                await self._close_tab(port, tab_id)
                self._active_tabs = max(0, self._active_tabs - 1)
                self._last_used_mono = time.monotonic()

        items = val.get("items") or []
        if not items:
            body_low = str(val.get("bodyText") or "").lower()
            if any(marker in body_low for marker in _BING_CHALLENGE_MARKERS):
                raise SearchBackendError("edge_bot_challenge", cooldown_s=300.0)
            return []

        rows: list[dict[str, Any]] = []
        seen_urls: set[str] = set()
        for item in items:
            if not isinstance(item, dict):
                continue
            unwrapped = unwrap_bing_url(str(item.get("url") or ""))
            if not unwrapped or unwrapped in seen_urls:
                continue
            try:
                validate_public_url(unwrapped)
            except SSRFBlockedError:
                continue
            title = " ".join(str(item.get("title") or "").split())
            snippet = " ".join(str(item.get("snippet") or "").split())
            if not title:
                continue
            seen_urls.add(unwrapped)
            rows.append(
                {
                    "title": title,
                    "url": unwrapped,
                    "snippet": snippet,
                    "published_at": None,
                }
            )
            if len(rows) >= limit:
                break
        return rows

    async def render_page(
        self,
        url: str,
        max_chars: int = 8000,
        *,
        timeout_s: float = 20.0,
    ) -> dict[str, Any]:
        """Render a public JS webpage inside an SSRF-guarded ephemeral Edge tab."""
        clean_url = validate_public_url(url)
        if not self.proxy:
            parts = urlsplit(clean_url)
            host = (parts.hostname or "").rstrip(".").lower()
            port_num = parts.port or (443 if parts.scheme.lower() == "https" else 80)
            await resolve_and_validate_host(host, port_num)

        char_limit = max(500, min(16000, int(max_chars)))

        async with self._tab_sem:
            port = await self._ensure_started()
            self._active_tabs += 1
            tab_id = ""
            try:
                tab_id, ws_url = await self._open_tab(port)
                subreq_count = 0
                cdp_holder: list[_CDPSession] = []

                async def _on_cdp_event(msg: dict[str, Any]) -> None:
                    nonlocal subreq_count
                    if msg.get("method") != "Fetch.requestPaused" or not cdp_holder:
                        return
                    session = cdp_holder[0]
                    params = msg.get("params") or {}
                    rid = params.get("requestId")
                    req = params.get("request") or {}
                    req_url = str(req.get("url") or "")
                    res_type = str(params.get("resourceType") or "")
                    subreq_count += 1
                    allowed = False
                    if subreq_count <= MAX_RENDER_SUBRESOURCES:
                        try:
                            validate_public_url(req_url)
                            if res_type == "Document" and not self.proxy:
                                p_parts = urlsplit(req_url)
                                p_host = (p_parts.hostname or "").rstrip(".").lower()
                                p_port = p_parts.port or (443 if p_parts.scheme.lower() == "https" else 80)
                                await resolve_and_validate_host(p_host, p_port)
                            allowed = True
                        except Exception:
                            allowed = False
                    with contextlib.suppress(Exception):
                        if allowed:
                            await session.send("Fetch.continueRequest", {"requestId": rid}, timeout=4.0)
                        else:
                            await session.send(
                                "Fetch.failRequest",
                                {"requestId": rid, "errorReason": "BlockedByClient"},
                                timeout=4.0,
                            )

                async with _CDPSession(ws_url, on_event=_on_cdp_event) as cdp:
                    cdp_holder.append(cdp)
                    await self._deny_downloads(cdp)
                    await cdp.send("Page.enable", timeout=5.0)
                    await cdp.send("Fetch.enable", {"patterns": [{"urlPattern": "*"}]}, timeout=5.0)
                    await cdp.send("Page.navigate", {"url": clean_url}, timeout=10.0)

                    deadline = time.monotonic() + min(max(timeout_s, 4.0), 20.0)
                    saw_complete = False
                    while time.monotonic() < deadline:
                        await asyncio.sleep(0.3)
                        state_res = await cdp.send(
                            "Runtime.evaluate",
                            {"expression": "document.readyState", "returnByValue": True},
                            timeout=5.0,
                        )
                        if (state_res.get("result") or {}).get("value") == "complete":
                            saw_complete = True
                            break
                    if saw_complete:
                        await asyncio.sleep(min(1.0, max(0.0, deadline - time.monotonic())))

                    extract_res = await cdp.send(
                        "Runtime.evaluate",
                        {"expression": _RENDER_EXTRACT_JS, "returnByValue": True},
                        timeout=6.0,
                    )
                    doc = (extract_res.get("result") or {}).get("value")
                    if not isinstance(doc, dict):
                        doc = {}
            finally:
                await self._close_tab(port, tab_id)
                self._active_tabs = max(0, self._active_tabs - 1)
                self._last_used_mono = time.monotonic()

        final_url = str(doc.get("finalUrl") or clean_url).strip() or clean_url
        validate_public_url(final_url)

        title = " ".join(str(doc.get("title") or "").split())[:300]
        raw_text = str(doc.get("text") or "")
        lines = [" ".join(line.split()) for line in raw_text.splitlines()]
        clean_text = "\n".join(line for line in lines if line).strip()

        low = clean_text.lower()
        if len(clean_text) < 250 and any(marker in low for marker in _RENDER_CHALLENGE_MARKERS):
            raise SearchBackendError("edge_render_bot_challenge")

        safe_links: list[str] = []
        for link in doc.get("links") or []:
            try:
                safe = validate_public_url(str(link))
            except SSRFBlockedError:
                continue
            if safe not in safe_links:
                safe_links.append(safe)
            if len(safe_links) >= 12:
                break

        truncated = len(clean_text) > char_limit
        return {
            "url": final_url,
            "title": title,
            "content": clean_text[:char_limit],
            "links": safe_links,
            "truncated": truncated,
            "fetched_at": time.time(),
            "rendered_js": True,
        }


__all__ = [
    "EDGE_BROWSER_USER_AGENT",
    "LocalBrowserBridge",
    "MAX_RENDER_SUBRESOURCES",
    "find_local_browser_executable",
    "unwrap_bing_url",
]
