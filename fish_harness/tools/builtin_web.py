"""Standalone parallel SSRF-safe web_search and web_fetch tools.

Zero external sidecar dependencies:
- Built-in async search backends: **Tavily**, **Exa** (API or keyless **Exa MCP**),
  **SearXNG**, and keyless **DuckDuckGo HTML** fallback (all using ``httpx.AsyncClient``).
- Built-in SSRF-safe DNS/IP-pinned ``web_fetch`` (blocking loopback, private,
  link-local, multicast, reserved, and unspecified IPv4/IPv6 addresses across
  DNS resolution and every redirect hop, pinning the validated IP with TLS SNI,
  bounded per-host ``asyncio.Semaphore(2)``, and stdlib HTML-to-readable-text extraction).
- No lexical rejection gate on search results: returns raw ranked results so the
  reasoning LLM judges relevance directly.
"""

from __future__ import annotations

import asyncio
import html as html_lib
import ipaddress
import json
import logging
import re
import socket
import time
from html.parser import HTMLParser
from typing import Any, Awaitable, Callable
from urllib.parse import parse_qs, unquote, urljoin, urlsplit, urlunsplit

import httpx

from fish_harness.config import HarnessConfig
from fish_harness.types import LLMToolSpec, ToolContext, ToolExecutionResult

from .registry import ToolRegistry

logger = logging.getLogger("fish_harness.tools.builtin_web")

SearchBackendFn = Callable[[str, int], Awaitable[list[dict[str, Any]]]]
FetchBackendFn = Callable[[str, int], Awaitable[dict[str, Any]]]
HostResolverFn = Callable[[str, int], Awaitable[list[str]]]

DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (compatible; FishHarness/0.1; +https://github.com/bianwuqiong/fish-harness)"
)
BROWSER_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
MAX_FETCH_BYTES = 2 * 1024 * 1024
MAX_REDIRECTS = 3
EXA_MCP_ENDPOINT = "https://mcp.exa.ai/mcp?tools=web_search_exa"
MAX_EXA_MCP_BYTES = 1 * 1024 * 1024
DEFAULT_COOLDOWN_S = 300.0

_SECRET_QUERY_RE = re.compile(
    r"<\s*/?\s*(?:sender|event|message|turn_context|pinned_memory)\b"
    r"|\b(?:api[_ -]?key|access[_ -]?token|password|secret|authorization|cookie)\s*[:=]"
    r"|\bBearer\s+\S+|\bsk-[A-Za-z0-9_-]{12,}",
    re.IGNORECASE,
)


class SSRFBlockedError(ValueError):
    """Raised when a URL or resolved IP target fails public-network SSRF validation."""

    def __init__(self, code: str = "url_blocked", detail: str = "") -> None:
        self.code = code
        super().__init__(detail or code)


class SearchBackendError(RuntimeError):
    """Raised when a search backend fails with a structured code and optional cooldown."""

    def __init__(self, code: str, detail: str = "", *, cooldown_s: float = 0.0) -> None:
        self.code = code
        self.cooldown_s = max(0.0, float(cooldown_s))
        super().__init__(detail or code)


class PerHostLimiter:
    """Per-host concurrency cap replacing legacy global single-flight serialization."""

    def __init__(self, max_per_host: int = 2) -> None:
        self.max_per_host = max(1, int(max_per_host))
        self._semaphores: dict[str, asyncio.Semaphore] = {}

    def semaphore_for(self, key: str) -> asyncio.Semaphore:
        norm = (key or "_default").strip().lower()
        sem = self._semaphores.get(norm)
        if sem is None:
            sem = asyncio.Semaphore(self.max_per_host)
            self._semaphores[norm] = sem
        return sem


def _is_public_ip_address(raw_ip: str) -> bool:
    try:
        addr = ipaddress.ip_address(raw_ip.strip())
    except ValueError:
        return False
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    return bool(
        addr.is_global
        and not addr.is_private
        and not addr.is_loopback
        and not addr.is_link_local
        and not addr.is_multicast
        and not addr.is_reserved
        and not addr.is_unspecified
    )


def validate_public_url(url: str) -> str:
    """Validate that ``url`` is a public HTTP(S) URL on port 80/443 without credentials."""
    if not isinstance(url, str) or not url or len(url) > 8192:
        raise SSRFBlockedError("url_blocked", "invalid url length")
    if any(ord(c) < 33 or ord(c) == 127 for c in url):
        raise SSRFBlockedError("url_blocked", "url contains whitespace or control chars")

    parts = urlsplit(url)
    scheme = (parts.scheme or "").lower()
    host = (parts.hostname or "").rstrip(".").lower()
    if scheme not in {"http", "https"} or not host:
        raise SSRFBlockedError("url_blocked", "only http/https public URLs are allowed")
    if parts.username is not None or parts.password is not None:
        raise SSRFBlockedError("url_blocked", "embedded credentials are forbidden")
    if parts.port is not None and parts.port not in {80, 443}:
        raise SSRFBlockedError("url_blocked", "only default ports 80/443 are allowed")
    if host == "localhost" or host.endswith((".localhost", ".local", ".internal", ".arpa")):
        raise SSRFBlockedError("url_blocked", "local hostnames are forbidden")

    try:
        ipaddress.ip_address(host)
    except ValueError:
        if "." not in host:
            raise SSRFBlockedError("url_blocked", "single-label hostname blocked") from None
    else:
        if not _is_public_ip_address(host):
            raise SSRFBlockedError("url_blocked", "non-public IP literal blocked")

    return url


async def resolve_and_validate_host(host: str, port: int) -> list[str]:
    """Resolve DNS off the event loop and verify EVERY returned IP is globally routable."""
    clean_host = host.strip().rstrip(".")
    try:
        ipaddress.ip_address(clean_host)
    except ValueError:
        pass
    else:
        if not _is_public_ip_address(clean_host):
            raise SSRFBlockedError("dns_blocked", f"non-public IP {clean_host}")
        return [clean_host]

    def _lookup() -> list[str]:
        infos = socket.getaddrinfo(clean_host, port, type=socket.SOCK_STREAM)
        ips: list[str] = []
        for _family, _type, _proto, _canon, sockaddr in infos:
            ip_str = str(sockaddr[0])
            if ip_str not in ips:
                ips.append(ip_str)
        return ips

    try:
        ips = await asyncio.to_thread(_lookup)
    except OSError as exc:
        raise SSRFBlockedError("dns_resolution_failed", f"DNS lookup failed for {clean_host}: {exc}") from None

    if not ips:
        raise SSRFBlockedError("dns_resolution_failed", f"No addresses resolved for {clean_host}")
    for ip_str in ips:
        if not _is_public_ip_address(ip_str):
            raise SSRFBlockedError("ssrf_private_ip", f"Resolved non-public IP {ip_str} for {clean_host}")
    return ips


class _ReadableHTMLParser(HTMLParser):
    """Lightweight stdlib HTML-to-readable-text, title, and link extractor."""

    _SKIP_TAGS = frozenset({"script", "style", "noscript", "svg", "template", "iframe", "head"})
    _BLOCK_TAGS = frozenset(
        {"p", "div", "section", "article", "main", "header", "footer", "li", "tr", "br", "hr",
         "h1", "h2", "h3", "h4", "h5", "h6", "blockquote", "pre", "dt", "dd"}
    )

    def __init__(self, base_url: str) -> None:
        super().__init__(convert_charrefs=True)
        self.base_url = base_url
        self._skip_depth = 0
        self._in_title = False
        self._title_parts: list[str] = []
        self._text_parts: list[str] = []
        self.links: list[str] = []
        self._seen_links: set[str] = set()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t == "title":
            self._in_title = True
        if t in self._SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return
        if t in self._BLOCK_TAGS:
            self._text_parts.append("\n")
        if t == "a" and len(self.links) < 16:
            attr_map = {k.lower(): (v or "") for k, v in attrs}
            href = attr_map.get("href", "").strip()
            if href and not href.startswith(("#", "javascript:", "mailto:", "tel:")):
                abs_url = urljoin(self.base_url, href)
                if abs_url.startswith(("http://", "https://")) and abs_url not in self._seen_links:
                    self._seen_links.add(abs_url)
                    self.links.append(abs_url)

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "title":
            self._in_title = False
        if t in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
            return
        if self._skip_depth == 0 and t in self._BLOCK_TAGS:
            self._text_parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self._title_parts.append(data)
            return
        if self._skip_depth > 0:
            return
        if data:
            self._text_parts.append(data)

    def finalize(self, max_chars: int) -> tuple[str, str, list[str], bool]:
        title = " ".join("".join(self._title_parts).split())[:300]
        raw_text = "".join(self._text_parts)
        lines = [" ".join(line.split()) for line in raw_text.splitlines()]
        clean_text = "\n".join(line for line in lines if line).strip()
        truncated = len(clean_text) > max_chars
        return title, clean_text[:max_chars], self.links[:12], truncated


def extract_readable_html(raw_html: str, *, base_url: str, max_chars: int = 8000) -> dict[str, Any]:
    """Convert raw HTML into title, clean readable text, and public links."""
    parser = _ReadableHTMLParser(base_url=base_url)
    parser.feed(raw_html)
    parser.close()
    title, content, links, truncated = parser.finalize(max_chars)
    return {
        "title": title,
        "content": content,
        "links": links,
        "truncated": truncated,
    }


def _build_pinned_request(url: str, pinned_ip: str) -> tuple[str, dict[str, str], dict[str, Any]]:
    """Build IP-pinned URL + Host header + TLS SNI extension to eliminate DNS rebinding."""
    parts = urlsplit(url)
    orig_host = parts.hostname or ""
    default_port = 443 if parts.scheme.lower() == "https" else 80
    port = parts.port or default_port
    ip_netloc = f"[{pinned_ip}]" if ":" in pinned_ip else pinned_ip
    if port != default_port:
        ip_netloc = f"{ip_netloc}:{port}"
    host_header = orig_host if port == default_port else f"{orig_host}:{port}"
    pinned_url = urlunsplit((parts.scheme, ip_netloc, parts.path or "/", parts.query, ""))
    headers = {"Host": host_header}
    extensions: dict[str, Any] = {}
    if parts.scheme.lower() == "https" and orig_host:
        try:
            sni_host = orig_host.encode("idna").decode("ascii")
        except UnicodeError:
            sni_host = orig_host
        extensions["sni_hostname"] = sni_host
    return pinned_url, headers, extensions


async def _ssrf_stream_get(
    url: str,
    *,
    timeout_s: float = 15.0,
    max_bytes: int = MAX_FETCH_BYTES,
    max_redirects: int = MAX_REDIRECTS,
    proxy: str = "",
    transport: httpx.AsyncBaseTransport | None = None,
    resolver: HostResolverFn | None = None,
    extra_headers: dict[str, str] | None = None,
) -> tuple[str, str, bytes]:
    """Perform an SSRF-checked, DNS/IP-pinned HTTP(S) GET with redirect re-validation.

    Returns ``(final_url, content_type, body_bytes)``.
    """
    current_url = validate_public_url(url)
    use_proxy = bool(proxy.strip()) and transport is None
    client_kwargs: dict[str, Any] = {
        "timeout": httpx.Timeout(timeout_s, connect=min(10.0, timeout_s)),
        "follow_redirects": False,
        "trust_env": False,
    }
    if transport is not None:
        client_kwargs["transport"] = transport
    elif use_proxy:
        client_kwargs["proxy"] = proxy.strip()

    resolve_fn = resolver or resolve_and_validate_host

    async with httpx.AsyncClient(**client_kwargs) as client:
        for _hop in range(max_redirects + 1):
            parts = urlsplit(current_url)
            host = (parts.hostname or "").rstrip(".").lower()
            port = parts.port or (443 if parts.scheme.lower() == "https" else 80)

            headers = {"User-Agent": DEFAULT_USER_AGENT, "Accept-Encoding": "gzip, deflate"}
            if extra_headers:
                headers.update(extra_headers)
            extensions: dict[str, Any] = {}
            req_url = current_url

            # Always resolve & validate DNS unless running against an explicit proxy.
            if not use_proxy:
                ips = await resolve_fn(host, port)
                if transport is None:
                    req_url, pin_headers, extensions = _build_pinned_request(current_url, ips[0])
                    headers.update(pin_headers)

            async with client.stream("GET", req_url, headers=headers, extensions=extensions) as resp:
                if resp.status_code in (301, 302, 303, 307, 308):
                    location = (resp.headers.get("location") or "").strip()
                    if not location:
                        raise SSRFBlockedError("invalid_redirect", "missing redirect location")
                    current_url = validate_public_url(urljoin(current_url, location))
                    continue

                if resp.status_code != 200:
                    raise RuntimeError(f"http_{resp.status_code}")

                content_type = (resp.headers.get("content-type") or "").split(";")[0].strip().lower()
                buf = bytearray()
                async for chunk in resp.aiter_bytes(chunk_size=16384):
                    if len(buf) + len(chunk) > max_bytes:
                        if content_type.startswith("text/") or "html" in content_type:
                            remaining = max_bytes - len(buf)
                            if remaining > 0:
                                buf.extend(chunk[:remaining])
                            break
                        raise ValueError("response_too_large")
                    buf.extend(chunk)
                return current_url, content_type, bytes(buf)

    raise SSRFBlockedError("too_many_redirects", "exceeded redirect limit")


async def download_public_bytes(
    url: str,
    *,
    max_bytes: int = 8 * 1024 * 1024,
    timeout_s: float = 30.0,
    proxy: str = "",
    transport: httpx.AsyncBaseTransport | None = None,
    resolver: HostResolverFn | None = None,
) -> bytes:
    """Download raw bytes from a public HTTP(S) URL with full SSRF & DNS-pinning protection."""
    _, _, data = await _ssrf_stream_get(
        url,
        timeout_s=timeout_s,
        max_bytes=max_bytes,
        proxy=proxy,
        transport=transport,
        resolver=resolver,
    )
    return data


async def fetch_public_url(
    url: str,
    max_chars: int = 8000,
    *,
    timeout_s: float = 15.0,
    proxy: str = "",
    transport: httpx.AsyncBaseTransport | None = None,
    resolver: HostResolverFn | None = None,
) -> dict[str, Any]:
    """Fetch and extract readable text/title/links from a public webpage safely."""
    final_url, content_type, raw_bytes = await _ssrf_stream_get(
        url,
        timeout_s=timeout_s,
        max_bytes=MAX_FETCH_BYTES,
        proxy=proxy,
        transport=transport,
        resolver=resolver,
        extra_headers={"Accept": "text/html,application/xhtml+xml,text/plain,application/json;q=0.8,*/*;q=0.2"},
    )
    decoded = raw_bytes.decode("utf-8", errors="replace")
    if "html" in content_type or "<html" in decoded[:1024].lower():
        extracted = extract_readable_html(decoded, base_url=final_url, max_chars=max_chars)
        return {
            "url": final_url,
            "title": extracted["title"],
            "content": extracted["content"],
            "links": extracted["links"],
            "truncated": extracted["truncated"],
            "fetched_at": time.time(),
        }
    clean = decoded.strip()
    return {
        "url": final_url,
        "title": "",
        "content": clean[:max_chars],
        "links": [],
        "truncated": len(clean) > max_chars,
        "fetched_at": time.time(),
    }


# ---------------------------------------------------------------------------
# Standalone Async Search Backends: Tavily, Exa, SearXNG, DuckDuckGo HTML
# ---------------------------------------------------------------------------


def _make_search_client(
    *,
    timeout_s: float,
    proxy: str = "",
    transport: httpx.AsyncBaseTransport | None = None,
) -> httpx.AsyncClient:
    kwargs: dict[str, Any] = {
        "timeout": httpx.Timeout(timeout_s, connect=min(8.0, timeout_s)),
        "follow_redirects": True,
        "trust_env": False,
    }
    if transport is not None:
        kwargs["transport"] = transport
    elif proxy.strip():
        kwargs["proxy"] = proxy.strip()
    return httpx.AsyncClient(**kwargs)


async def search_tavily(
    query: str,
    max_results: int = 6,
    *,
    api_key: str,
    timeout_s: float = 15.0,
    proxy: str = "",
    transport: httpx.AsyncBaseTransport | None = None,
) -> list[dict[str, Any]]:
    """Query the Tavily Search API."""
    if not api_key.strip():
        raise ValueError("tavily_api_key_missing")
    async with _make_search_client(timeout_s=timeout_s, proxy=proxy, transport=transport) as client:
        resp = await client.post(
            "https://api.tavily.com/search",
            json={
                "api_key": api_key.strip(),
                "query": query,
                "max_results": max(1, min(10, int(max_results))),
                "search_depth": "basic",
            },
            headers={"User-Agent": DEFAULT_USER_AGENT},
        )
        if resp.status_code != 200:
            raise SearchBackendError(
                f"tavily_http_{resp.status_code}",
                cooldown_s=DEFAULT_COOLDOWN_S if resp.status_code == 429 else 0.0,
            )
        data = resp.json()
    rows: list[dict[str, Any]] = []
    for item in data.get("results") or []:
        if not isinstance(item, dict):
            continue
        rows.append(
            {
                "title": str(item.get("title") or ""),
                "url": str(item.get("url") or ""),
                "snippet": str(item.get("content") or item.get("snippet") or ""),
                "published_at": item.get("published_date"),
            }
        )
    return rows


async def search_exa(
    query: str,
    max_results: int = 6,
    *,
    api_key: str,
    timeout_s: float = 15.0,
    proxy: str = "",
    transport: httpx.AsyncBaseTransport | None = None,
) -> list[dict[str, Any]]:
    """Query the Exa Search API."""
    if not api_key.strip():
        raise ValueError("exa_api_key_missing")
    async with _make_search_client(timeout_s=timeout_s, proxy=proxy, transport=transport) as client:
        resp = await client.post(
            "https://api.exa.ai/search",
            headers={
                "x-api-key": api_key.strip(),
                "Content-Type": "application/json",
                "User-Agent": DEFAULT_USER_AGENT,
            },
            json={
                "query": query,
                "numResults": max(1, min(10, int(max_results))),
                "contents": {"highlights": True},
            },
        )
        if resp.status_code != 200:
            raise SearchBackendError(
                f"exa_http_{resp.status_code}",
                cooldown_s=DEFAULT_COOLDOWN_S if resp.status_code == 429 else 0.0,
            )
        data = resp.json()
    rows: list[dict[str, Any]] = []
    for item in data.get("results") or []:
        if not isinstance(item, dict):
            continue
        highlights = item.get("highlights")
        if isinstance(highlights, list) and highlights:
            snippet = " ".join(str(h) for h in highlights if h)
        else:
            snippet = str(item.get("text") or item.get("summary") or "")
        rows.append(
            {
                "title": str(item.get("title") or ""),
                "url": str(item.get("url") or ""),
                "snippet": snippet,
                "published_at": item.get("publishedDate"),
            }
        )
    return rows


def parse_exa_mcp_text(raw_text: str) -> list[dict[str, Any]]:
    """Parse Exa MCP ``web_search_exa`` text or JSON payload into search result rows."""
    text = str(raw_text or "").strip()
    if not text:
        return []

    if text.startswith(("{", "[")):
        try:
            parsed = json.loads(text)
        except ValueError:
            parsed = None
        if isinstance(parsed, dict):
            parsed = parsed.get("results") or parsed.get("items") or []
        if isinstance(parsed, list):
            json_rows: list[dict[str, Any]] = []
            for item in parsed:
                if not isinstance(item, dict):
                    continue
                highlights = item.get("highlights")
                if isinstance(highlights, list) and highlights:
                    snippet = " ".join(str(h) for h in highlights if h)
                else:
                    snippet = str(item.get("text") or item.get("summary") or item.get("snippet") or "")
                pub = item.get("publishedDate") or item.get("published")
                if isinstance(pub, str) and pub.strip().lower() in ("", "n/a", "none", "null"):
                    pub = None
                json_rows.append(
                    {
                        "title": str(item.get("title") or ""),
                        "url": str(item.get("url") or ""),
                        "snippet": snippet,
                        "published_at": pub,
                    }
                )
            if json_rows:
                return json_rows

    blocks = re.split(r"\r?\n\s*---\s*\r?\n+(?=Title:\s*)", text)
    if len(blocks) == 1:
        blocks = [b for b in re.split(r"(?:^|\r?\n)(?=Title:\s*)", text) if b.strip()]

    rows: list[dict[str, Any]] = []
    for block in blocks:
        title = ""
        url = ""
        published_at: str | None = None
        snippet_lines: list[str] = []
        in_body = False
        for line in block.splitlines():
            stripped = line.strip()
            if not in_body:
                if stripped.startswith("Title:"):
                    title = stripped[6:].strip()
                    continue
                if stripped.startswith("URL:"):
                    url = stripped[4:].strip()
                    continue
                if stripped.startswith("Published Date:"):
                    val = stripped[15:].strip()
                    published_at = None if val.lower() in ("", "n/a", "none", "null") else val
                    continue
                if stripped.startswith("Published:"):
                    val = stripped[10:].strip()
                    published_at = None if val.lower() in ("", "n/a", "none", "null") else val
                    continue
                if stripped.startswith("Author:"):
                    continue
                for body_prefix in ("Highlights:", "Text:", "Summary:", "Snippet:"):
                    if stripped.startswith(body_prefix):
                        in_body = True
                        rest = stripped[len(body_prefix) :].strip()
                        if rest:
                            snippet_lines.append(rest)
                        break
                if in_body:
                    continue
                if url and stripped:
                    snippet_lines.append(stripped)
            else:
                if stripped:
                    snippet_lines.append(stripped)
        if url:
            rows.append(
                {
                    "title": title,
                    "url": url,
                    "snippet": " ".join(snippet_lines),
                    "published_at": published_at,
                }
            )
    return rows


async def search_exa_mcp(
    query: str,
    max_results: int = 6,
    *,
    endpoint: str = EXA_MCP_ENDPOINT,
    timeout_s: float = 15.0,
    proxy: str = "",
    transport: httpx.AsyncBaseTransport | None = None,
) -> list[dict[str, Any]]:
    """Keyless Exa MCP JSON-RPC ``web_search_exa`` search backend (zero extra dependencies)."""
    limit = max(1, min(10, int(max_results)))
    client_kwargs: dict[str, Any] = {
        "timeout": httpx.Timeout(timeout_s, connect=min(8.0, timeout_s)),
        "follow_redirects": False,
        "trust_env": False,
    }
    if transport is not None:
        client_kwargs["transport"] = transport
    elif proxy.strip():
        client_kwargs["proxy"] = proxy.strip()

    rpc_payload = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": "web_search_exa",
            "arguments": {
                "query": query,
                "numResults": limit,
            },
        },
    }
    headers = {
        "User-Agent": DEFAULT_USER_AGENT,
        "Accept": "application/json, text/event-stream",
        "Content-Type": "application/json",
    }

    async with httpx.AsyncClient(**client_kwargs) as client:
        async with client.stream("POST", endpoint, json=rpc_payload, headers=headers) as resp:
            if resp.status_code != 200:
                raise SearchBackendError(
                    f"exa_mcp_http_{resp.status_code}",
                    cooldown_s=DEFAULT_COOLDOWN_S if resp.status_code == 429 else 0.0,
                )
            content_type = (resp.headers.get("content-type") or "").lower()
            buf = bytearray()
            async for chunk in resp.aiter_bytes(chunk_size=16384):
                remaining = MAX_EXA_MCP_BYTES - len(buf)
                if remaining <= 0:
                    break
                buf.extend(chunk[:remaining])
            raw_body = bytes(buf).decode("utf-8", errors="replace").strip()

    if not raw_body:
        return []

    frames: list[dict[str, Any]] = []
    if "text/event-stream" in content_type or "\ndata:" in raw_body or raw_body.startswith(("event:", "data:")):
        for line in raw_body.splitlines():
            stripped = line.strip()
            if not stripped.startswith("data:"):
                continue
            payload_str = stripped[5:].strip()
            if not payload_str or payload_str == "[DONE]":
                continue
            try:
                obj = json.loads(payload_str)
            except ValueError:
                continue
            if isinstance(obj, dict):
                frames.append(obj)
    else:
        try:
            obj = json.loads(raw_body)
            if isinstance(obj, dict):
                frames.append(obj)
        except ValueError as exc:
            raise SearchBackendError("exa_mcp_invalid_json") from exc

    rows: list[dict[str, Any]] = []
    for frame in frames:
        if frame.get("error"):
            raise SearchBackendError("exa_mcp_rpc_error")
        result = frame.get("result")
        if not isinstance(result, dict):
            continue
        if result.get("isError"):
            raise SearchBackendError("exa_mcp_tool_error")
        content = result.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    rows.extend(parse_exa_mcp_text(part["text"]))
        elif isinstance(result.get("results"), list):
            rows.extend(parse_exa_mcp_text(json.dumps(result)))

    safe_rows: list[dict[str, Any]] = []
    for row in rows:
        url = str(row.get("url") or "").strip()
        try:
            validate_public_url(url)
        except SSRFBlockedError:
            continue
        safe_rows.append(row)
        if len(safe_rows) >= limit:
            break
    return safe_rows


async def search_searxng(
    query: str,
    max_results: int = 6,
    *,
    base_url: str,
    timeout_s: float = 15.0,
    proxy: str = "",
    transport: httpx.AsyncBaseTransport | None = None,
) -> list[dict[str, Any]]:
    """Query a self-hosted SearXNG JSON search instance."""
    clean_base = base_url.strip().rstrip("/")
    if not clean_base or not clean_base.lower().startswith(("http://", "https://")):
        raise ValueError("searxng_url_missing")
    endpoint = clean_base if clean_base.endswith("/search") else f"{clean_base}/search"
    async with _make_search_client(timeout_s=timeout_s, proxy=proxy, transport=transport) as client:
        resp = await client.get(
            endpoint,
            params={"q": query, "format": "json"},
            headers={"User-Agent": DEFAULT_USER_AGENT, "Accept": "application/json"},
        )
        if resp.status_code != 200:
            raise SearchBackendError(
                f"searxng_http_{resp.status_code}",
                cooldown_s=DEFAULT_COOLDOWN_S if resp.status_code == 429 else 0.0,
            )
        data = resp.json()
    rows: list[dict[str, Any]] = []
    for item in (data.get("results") or [])[: max(1, min(10, int(max_results)))]:
        if not isinstance(item, dict):
            continue
        rows.append(
            {
                "title": str(item.get("title") or ""),
                "url": str(item.get("url") or ""),
                "snippet": str(item.get("content") or item.get("snippet") or ""),
                "published_at": item.get("publishedDate"),
            }
        )
    return rows


class _DuckDuckGoHTMLParser(HTMLParser):
    """Parse DuckDuckGo HTML search result links and snippets using stdlib HTMLParser."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: list[dict[str, str]] = []
        self._in_title = False
        self._in_snippet = False
        self._cur_title: list[str] = []
        self._cur_url: str = ""
        self._cur_snippet: list[str] = []

    @staticmethod
    def _unwrap_ddg_url(href: str) -> str:
        raw = html_lib.unescape(href.strip())
        if raw.startswith("//"):
            raw = "https:" + raw
        parts = urlsplit(raw)
        if parts.netloc.endswith("duckduckgo.com") and parts.path.startswith("/l/"):
            qs = parse_qs(parts.query)
            uddg = qs.get("uddg")
            if uddg and uddg[0]:
                return unquote(uddg[0])
        return raw

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        cls_tokens = set(attr_map.get("class", "").split())
        if tag.lower() == "a" and "result__a" in cls_tokens:
            self._in_title = True
            self._cur_title = []
            self._cur_url = self._unwrap_ddg_url(attr_map.get("href", ""))
        elif "result__snippet" in cls_tokens:
            self._in_snippet = True
            self._cur_snippet = []

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "a" and self._in_title:
            self._in_title = False
            title = " ".join("".join(self._cur_title).split())
            if self._cur_url and title:
                self.results.append({"title": title, "url": self._cur_url, "snippet": ""})
        elif self._in_snippet and t in {"a", "div", "span"}:
            self._in_snippet = False
            snippet = " ".join("".join(self._cur_snippet).split())
            if snippet and self.results and not self.results[-1]["snippet"]:
                self.results[-1]["snippet"] = snippet

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self._cur_title.append(data)
        elif self._in_snippet:
            self._cur_snippet.append(data)


def parse_duckduckgo_html(raw_html: str) -> list[dict[str, Any]]:
    """Extract search result rows from DuckDuckGo's HTML search page."""
    parser = _DuckDuckGoHTMLParser()
    parser.feed(raw_html)
    parser.close()
    return [dict(r) for r in parser.results]


async def search_duckduckgo_html(
    query: str,
    max_results: int = 6,
    *,
    timeout_s: float = 15.0,
    proxy: str = "",
    transport: httpx.AsyncBaseTransport | None = None,
) -> list[dict[str, Any]]:
    """Keyless DuckDuckGo HTML fallback search backend."""
    async with _make_search_client(timeout_s=timeout_s, proxy=proxy, transport=transport) as client:
        resp = await client.post(
            "https://html.duckduckgo.com/html/",
            data={"q": query},
            headers={
                "User-Agent": DEFAULT_USER_AGENT,
                "Accept": "text/html,application/xhtml+xml",
            },
        )
        if resp.status_code == 202:
            raise SearchBackendError("duckduckgo_bot_challenge", cooldown_s=DEFAULT_COOLDOWN_S)
        if resp.status_code == 429:
            raise SearchBackendError("duckduckgo_http_429", cooldown_s=DEFAULT_COOLDOWN_S)
        if resp.status_code != 200:
            raise SearchBackendError(f"duckduckgo_http_{resp.status_code}")
        raw_html = resp.text
    rows = parse_duckduckgo_html(raw_html)
    lowered = raw_html.lower()
    if not rows and ("bots use duckduckgo too" in lowered or "anomaly-modal" in lowered):
        raise SearchBackendError("duckduckgo_bot_challenge", cooldown_s=DEFAULT_COOLDOWN_S)
    return rows[: max(1, min(10, int(max_results)))]


class _YahooHTMLParser(HTMLParser):
    """Parse organic Yahoo Search HTML result cards and unwrap ``/RU=`` redirects."""

    _SKIP_TAGS = frozenset({"script", "style", "noscript", "svg", "template"})
    _AD_TOKENS = frozenset({"ad", "ads", "dd-ad", "ads-fr", "algo-ad"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: list[dict[str, Any]] = []
        self._skip_depth = 0
        self._in_card = False
        self._card_div_depth = 0
        self._in_h3 = False
        self._in_snippet = False
        self._snippet_div_depth = 0
        self._cur_a_href = ""
        self._cur_url = ""
        self._cur_title: list[str] = []
        self._cur_snippet: list[str] = []

    @staticmethod
    def _unwrap_yahoo_url(href: str) -> str:
        raw = html_lib.unescape(href.strip())
        m = re.search(r"/RU=([^/]+)/", raw)
        if m:
            raw = unquote(m.group(1))
        return raw.strip()

    @staticmethod
    def _is_valid_public_result_url(url: str) -> bool:
        if not url:
            return False
        parts = urlsplit(url)
        host = (parts.hostname or "").lower()
        if host == "rd.search.yahoo.com" or (host == "search.yahoo.com" and parts.path.startswith("/r/")):
            return False
        try:
            validate_public_url(url)
        except SSRFBlockedError:
            return False
        return True

    def _flush_card(self) -> None:
        title = " ".join("".join(self._cur_title).split())
        snippet = " ".join("".join(self._cur_snippet).split())
        url = self._cur_url
        if url and title and self._is_valid_public_result_url(url):
            self.results.append(
                {
                    "title": title,
                    "url": url,
                    "snippet": snippet,
                    "published_at": None,
                }
            )
        self._in_card = False
        self._card_div_depth = 0
        self._in_h3 = False
        self._in_snippet = False
        self._snippet_div_depth = 0
        self._cur_a_href = ""
        self._cur_url = ""
        self._cur_title = []
        self._cur_snippet = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return

        attr_map = {k.lower(): (v or "") for k, v in attrs}
        cls_tokens = set(attr_map.get("class", "").split())

        if not self._in_card:
            if t == "div" and "algo" in cls_tokens and not (cls_tokens & self._AD_TOKENS):
                self._in_card = True
                self._card_div_depth = 1
                self._in_h3 = False
                self._in_snippet = False
                self._snippet_div_depth = 0
                self._cur_a_href = ""
                self._cur_url = ""
                self._cur_title = []
                self._cur_snippet = []
            return

        if t == "div":
            self._card_div_depth += 1
            if self._in_snippet:
                self._snippet_div_depth += 1
            elif "compText" in cls_tokens:
                self._in_snippet = True
                self._snippet_div_depth = 1
        elif t == "a":
            unwrapped = self._unwrap_yahoo_url(attr_map.get("href", ""))
            self._cur_a_href = unwrapped
            if (self._in_h3 or attr_map.get("data-matarget") == "algo") and not self._cur_url and unwrapped:
                self._cur_url = unwrapped
        elif t == "h3":
            self._in_h3 = True
            if self._cur_a_href and not self._cur_url:
                self._cur_url = self._cur_a_href

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
            return
        if self._skip_depth > 0 or not self._in_card:
            return

        if t == "h3":
            self._in_h3 = False
        elif t == "a":
            self._cur_a_href = ""
        elif t == "div":
            if self._in_snippet:
                self._snippet_div_depth -= 1
                if self._snippet_div_depth <= 0:
                    self._in_snippet = False
                    self._snippet_div_depth = 0
            self._card_div_depth -= 1
            if self._card_div_depth <= 0:
                self._flush_card()

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0 or not self._in_card or not data:
            return
        if self._in_h3:
            self._cur_title.append(data)
        elif self._in_snippet:
            self._cur_snippet.append(data)

    def close(self) -> None:
        super().close()
        if self._in_card:
            self._flush_card()


def parse_yahoo_html(raw_html: str) -> list[dict[str, Any]]:
    """Extract organic search result rows from Yahoo Search HTML."""
    parser = _YahooHTMLParser()
    parser.feed(raw_html)
    parser.close()
    return [dict(r) for r in parser.results]


async def search_yahoo_html(
    query: str,
    max_results: int = 6,
    *,
    timeout_s: float = 15.0,
    proxy: str = "",
    transport: httpx.AsyncBaseTransport | None = None,
) -> list[dict[str, Any]]:
    """Keyless Yahoo Search HTML backend (with single transient 5xx retry)."""
    headers = {
        "User-Agent": BROWSER_USER_AGENT,
        "Accept": "text/html,application/xhtml+xml",
        "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
    }
    resp: httpx.Response | None = None
    async with _make_search_client(timeout_s=timeout_s, proxy=proxy, transport=transport) as client:
        for attempt in range(2):
            resp = await client.get(
                "https://search.yahoo.com/search",
                params={"p": query},
                headers=headers,
            )
            if resp.status_code in (500, 502, 503, 504) and attempt == 0:
                await asyncio.sleep(0.35)
                continue
            break
    assert resp is not None
    if resp.status_code == 429:
        raise SearchBackendError("yahoo_http_429", cooldown_s=DEFAULT_COOLDOWN_S)
    if resp.status_code != 200:
        raise SearchBackendError(f"yahoo_http_{resp.status_code}")
    return parse_yahoo_html(resp.text)[: max(1, min(10, int(max_results)))]


class _So360HTMLParser(HTMLParser):
    """Parse 360 Search (``so.com``) HTML organic result items."""

    _SKIP_TAGS = frozenset({"script", "style", "noscript", "svg", "template"})
    _SNIPPET_CLASSES = frozenset({"res-desc", "g-ellipsis", "res-rich-desc"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: list[dict[str, Any]] = []
        self._skip_depth = 0
        self._in_li = False
        self._li_depth = 0
        self._in_h3 = False
        self._in_title_a = False
        self._in_snippet = False
        self._snippet_tag = ""
        self._snippet_depth = 0
        self._in_cite = False
        self._cur_url = ""
        self._cur_title: list[str] = []
        self._cur_snippet: list[str] = []
        self._cur_fallback: list[str] = []

    @staticmethod
    def _is_valid_result_url(url: str) -> bool:
        if not url:
            return False
        parts = urlsplit(url)
        host = (parts.hostname or "").lower()
        if host.endswith("so.com") and parts.path.startswith("/link"):
            return False
        try:
            validate_public_url(url)
        except SSRFBlockedError:
            return False
        return True

    def _flush_item(self) -> None:
        title = " ".join("".join(self._cur_title).split())
        snippet = " ".join("".join(self._cur_snippet).split())
        if not snippet:
            snippet = " ".join("".join(self._cur_fallback).split())[:300]
        url = self._cur_url
        if url and title and self._is_valid_result_url(url):
            self.results.append(
                {
                    "title": title,
                    "url": url,
                    "snippet": snippet or title,
                    "published_at": None,
                }
            )
        self._in_li = False
        self._li_depth = 0
        self._in_h3 = False
        self._in_title_a = False
        self._in_snippet = False
        self._snippet_tag = ""
        self._snippet_depth = 0
        self._in_cite = False
        self._cur_url = ""
        self._cur_title = []
        self._cur_snippet = []
        self._cur_fallback = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return

        attr_map = {k.lower(): (v or "") for k, v in attrs}
        cls_tokens = set(attr_map.get("class", "").split())

        if not self._in_li:
            if t == "li" and "res-list" in cls_tokens:
                self._in_li = True
                self._li_depth = 1
                self._in_h3 = False
                self._in_title_a = False
                self._in_snippet = False
                self._snippet_tag = ""
                self._snippet_depth = 0
                self._in_cite = False
                self._cur_url = ""
                self._cur_title = []
                self._cur_snippet = []
                self._cur_fallback = []
            return

        if t == "li":
            self._li_depth += 1
        elif t == "h3" and ("res-title" in cls_tokens or not cls_tokens):
            self._in_h3 = True
        elif t == "a" and self._in_h3:
            self._in_title_a = True
            mdurl = html_lib.unescape(attr_map.get("data-mdurl", "").strip())
            href = html_lib.unescape(attr_map.get("href", "").strip())
            if not self._cur_url:
                self._cur_url = mdurl or href
        elif t == "cite" or "res-linkinfo" in cls_tokens:
            self._in_cite = True
        elif self._in_snippet and t == self._snippet_tag:
            self._snippet_depth += 1
        elif not self._in_snippet and t in ("p", "span", "div") and (cls_tokens & self._SNIPPET_CLASSES):
            self._in_snippet = True
            self._snippet_tag = t
            self._snippet_depth = 1

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
            return
        if self._skip_depth > 0 or not self._in_li:
            return

        if t == "a":
            self._in_title_a = False
        elif t == "h3":
            self._in_h3 = False
        elif t == "cite":
            self._in_cite = False
        elif self._in_snippet and t == self._snippet_tag:
            self._snippet_depth -= 1
            if self._snippet_depth <= 0:
                self._in_snippet = False
                self._snippet_tag = ""
                self._snippet_depth = 0
        elif t == "li":
            self._li_depth -= 1
            if self._li_depth <= 0:
                self._flush_item()

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0 or not self._in_li or not data:
            return
        if self._in_title_a:
            self._cur_title.append(data)
        elif self._in_snippet:
            self._cur_snippet.append(data)
        elif not self._in_h3 and not self._in_cite:
            self._cur_fallback.append(data)

    def close(self) -> None:
        super().close()
        if self._in_li:
            self._flush_item()


def parse_so360_html(raw_html: str) -> list[dict[str, Any]]:
    """Extract organic search result rows from 360 Search (``so.com``) HTML."""
    parser = _So360HTMLParser()
    parser.feed(raw_html)
    parser.close()
    return [dict(r) for r in parser.results]


async def search_so360_html(
    query: str,
    max_results: int = 6,
    *,
    timeout_s: float = 15.0,
    proxy: str = "",
    transport: httpx.AsyncBaseTransport | None = None,
) -> list[dict[str, Any]]:
    """Keyless 360 Search (``so.com``) HTML fallback backend."""
    headers = {
        "User-Agent": BROWSER_USER_AGENT,
        "Accept": "text/html,application/xhtml+xml",
        "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
    }
    async with _make_search_client(timeout_s=timeout_s, proxy=proxy, transport=transport) as client:
        resp = await client.get(
            "https://www.so.com/s",
            params={"q": query},
            headers=headers,
        )
    if resp.status_code == 429:
        raise SearchBackendError("so360_http_429", cooldown_s=DEFAULT_COOLDOWN_S)
    if resp.status_code != 200:
        raise SearchBackendError(f"so360_http_{resp.status_code}")
    raw_html = resp.text
    rows = parse_so360_html(raw_html)
    lowered = raw_html.lower()
    if not rows and ("antispider" in lowered or "安全验证" in raw_html or "请输入验证码" in raw_html):
        raise SearchBackendError("so360_bot_challenge", cooldown_s=DEFAULT_COOLDOWN_S)
    return rows[: max(1, min(10, int(max_results)))]


def _normalize_search_rows(
    rows: Any,
    *,
    engine_name: str,
    max_results: int,
) -> list[dict[str, Any]]:
    """Return raw ranked results WITHOUT any lexical rejection gate so the LLM judges relevance."""
    if not isinstance(rows, list):
        return []
    cleaned: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        url = str(row.get("url") or "").strip()
        title = " ".join(str(row.get("title") or "").split())[:300]
        snippet = " ".join(str(row.get("snippet") or "").split())[:600]
        if not url or url in seen_urls or (not title and not snippet):
            continue
        seen_urls.add(url)
        cleaned.append(
            {
                "title": title,
                "url": url,
                "snippet": snippet,
                "published_at": row.get("published_at"),
                "engine": engine_name,
            }
        )
        if len(cleaned) >= max_results:
            break
    return cleaned


def register_web_tools(
    registry: ToolRegistry,
    *,
    config: HarnessConfig,
    search_backends: dict[str, SearchBackendFn] | None = None,
    fetch_backend: FetchBackendFn | None = None,
    browser_bridge: Any | None = None,
    max_per_host: int | None = None,
) -> None:
    """Register parallel SSRF-safe ``web_search`` and ``web_fetch`` tools."""
    effective_max_per_host = max_per_host if max_per_host is not None else config.web_search.max_per_host
    limiter = PerHostLimiter(max_per_host=effective_max_per_host)
    ws_cfg = config.web_search

    effective_bridge = browser_bridge
    if effective_bridge is None and ws_cfg.browser_enabled and search_backends is None:
        from .browser_bridge import LocalBrowserBridge

        effective_bridge = LocalBrowserBridge(
            profile_dir=config.data_dir / "browser-search-profile",
            proxy=ws_cfg.proxy,
            executable_path=ws_cfg.browser_executable,
            idle_shutdown_s=ws_cfg.browser_idle_shutdown_s,
            max_tabs=ws_cfg.browser_max_tabs,
        )

    def _build_default_backends() -> dict[str, SearchBackendFn]:
        built: dict[str, SearchBackendFn] = {}
        if ws_cfg.get_tavily_api_key():
            async def _tavily(query: str, limit: int) -> list[dict[str, Any]]:
                return await search_tavily(
                    query,
                    limit,
                    api_key=ws_cfg.get_tavily_api_key(),
                    timeout_s=ws_cfg.timeout_s,
                    proxy=ws_cfg.proxy,
                )
            built["tavily"] = _tavily

        if ws_cfg.get_exa_api_key():
            async def _exa(query: str, limit: int) -> list[dict[str, Any]]:
                return await search_exa(
                    query,
                    limit,
                    api_key=ws_cfg.get_exa_api_key(),
                    timeout_s=ws_cfg.timeout_s,
                    proxy=ws_cfg.proxy,
                )
            built["exa"] = _exa
        else:
            async def _exa_mcp(query: str, limit: int) -> list[dict[str, Any]]:
                return await search_exa_mcp(
                    query,
                    limit,
                    timeout_s=ws_cfg.timeout_s,
                    proxy=ws_cfg.proxy,
                )
            built["exa"] = _exa_mcp

        if ws_cfg.searxng_url.strip():
            async def _searxng(query: str, limit: int) -> list[dict[str, Any]]:
                return await search_searxng(
                    query,
                    limit,
                    base_url=ws_cfg.searxng_url,
                    timeout_s=ws_cfg.timeout_s,
                    proxy=ws_cfg.proxy,
                )
            built["searxng"] = _searxng

        if effective_bridge is not None:
            async def _edge(query: str, limit: int) -> list[dict[str, Any]]:
                return await effective_bridge.search_bing(
                    query,
                    limit,
                    timeout_s=ws_cfg.timeout_s,
                )
            built["edge"] = _edge

        async def _yahoo(query: str, limit: int) -> list[dict[str, Any]]:
            return await search_yahoo_html(
                query,
                limit,
                timeout_s=ws_cfg.timeout_s,
                proxy=ws_cfg.proxy,
            )

        built["yahoo"] = _yahoo

        async def _so360(query: str, limit: int) -> list[dict[str, Any]]:
            return await search_so360_html(
                query,
                limit,
                timeout_s=ws_cfg.timeout_s,
                proxy=ws_cfg.proxy,
            )

        built["so360"] = _so360

        async def _ddg(query: str, limit: int) -> list[dict[str, Any]]:
            return await search_duckduckgo_html(
                query,
                limit,
                timeout_s=ws_cfg.timeout_s,
                proxy=ws_cfg.proxy,
            )

        built["duckduckgo"] = _ddg
        return built

    backends = dict(search_backends) if search_backends is not None else _build_default_backends()
    cooldown_until: dict[str, float] = {}

    def _ordered_engines(requested: str) -> list[str]:
        req = (requested or "auto").strip().lower()
        if req != "auto" and req in backends:
            return [req]
        pref = (ws_cfg.provider or "auto").strip().lower()
        default_order = ["tavily", "exa", "searxng", "edge", "yahoo", "so360", "duckduckgo"]
        if pref != "auto" and pref in default_order:
            preferred_order = [pref] + [e for e in default_order if e != pref]
        else:
            preferred_order = default_order
        out = [e for e in preferred_order if e in backends]
        for name in backends:
            if name not in out:
                out.append(name)
        return out

    # 1. web_search (read_only=True)
    async def handle_web_search(args: dict[str, Any], ctx: ToolContext) -> ToolExecutionResult:
        del ctx
        if not ws_cfg.enabled and search_backends is None:
            return ToolExecutionResult(
                tool_call_id="",
                name="web_search",
                output=json.dumps({"ok": False, "error": "web_search_disabled"}, ensure_ascii=False),
                is_error=True,
            )
        query = " ".join(str(args.get("query") or "").split()).strip()
        if len(query) < 2 or len(query) > 300:
            return ToolExecutionResult(
                tool_call_id="",
                name="web_search",
                output=json.dumps({"ok": False, "error": "invalid_query"}, ensure_ascii=False),
                is_error=True,
            )
        if _SECRET_QUERY_RE.search(query):
            return ToolExecutionResult(
                tool_call_id="",
                name="web_search",
                output=json.dumps(
                    {
                        "ok": False,
                        "error": "private_query_blocked",
                        "message": "Do not send secrets or internal XML tags to public search.",
                    },
                    ensure_ascii=False,
                ),
                is_error=True,
            )

        max_results = max(1, min(10, int(args.get("max_results") or 6)))
        engine = str(args.get("engine") or "auto").strip().lower()
        base_order = _ordered_engines(engine)
        if engine == "auto":
            now_mono = time.monotonic()
            active_order = [e for e in base_order if cooldown_until.get(e, 0.0) <= now_mono]
            engines_to_try = active_order if active_order else base_order
        else:
            engines_to_try = base_order

        errors: list[dict[str, str]] = []
        used_fallback = False

        for idx, eng in enumerate(engines_to_try):
            fn = backends[eng]
            sem = limiter.semaphore_for(f"search:{eng}")
            try:
                async with sem:
                    raw_rows = await fn(query, max_results)
                results = _normalize_search_rows(raw_rows, engine_name=eng, max_results=max_results)
                if results:
                    cooldown_until.pop(eng, None)
                    if idx > 0 or used_fallback:
                        logger.info(
                            "web_search succeeded via fallback engine=%s count=%d query_len=%d",
                            eng,
                            len(results),
                            len(query),
                        )
                    return ToolExecutionResult(
                        tool_call_id="",
                        name="web_search",
                        output=json.dumps(
                            {
                                "ok": True,
                                "query": query,
                                "engine": eng,
                                "count": len(results),
                                "results": results,
                            },
                            ensure_ascii=False,
                        ),
                        is_error=False,
                    )
                errors.append({"engine": eng, "error": "empty_results"})
                logger.warning("web_search backend=%s returned empty_results", eng)
                used_fallback = True
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                code = str(getattr(exc, "code", None) or type(exc).__name__)
                cooldown_s = float(getattr(exc, "cooldown_s", 0.0) or 0.0)
                raw_detail = " ".join(str(exc or "").split()).strip()
                safe_detail = re.sub(
                    r"(?i)(api[_-]?key|access[_-]?token|auth[_-]?token|token|secret|password)\s*([:=])\s*\S+",
                    r"\1\2***",
                    raw_detail,
                )[:120]
                if cooldown_s > 0.0:
                    cooldown_until[eng] = time.monotonic() + cooldown_s
                logger.warning(
                    "web_search backend=%s failed code=%s cooldown=%ss detail=%s",
                    eng,
                    code,
                    int(cooldown_s),
                    safe_detail,
                )
                attempt_entry: dict[str, str] = {"engine": eng, "error": code}
                if safe_detail:
                    attempt_entry["detail"] = safe_detail
                errors.append(attempt_entry)
                used_fallback = True

        if engine == "auto":
            for eng in base_order:
                if eng not in engines_to_try:
                    errors.append({"engine": eng, "error": "cooldown_skipped"})

        return ToolExecutionResult(
            tool_call_id="",
            name="web_search",
            output=json.dumps(
                {
                    "ok": False,
                    "query": query,
                    "error": "search_failed_all_engines",
                    "attempts": errors,
                    "results": [],
                },
                ensure_ascii=False,
            ),
            is_error=True,
        )

    registry.register(
        LLMToolSpec(
            name="web_search",
            description=(
                "联网搜索公开网页，直接返回排序后的原始标题、URL和摘要（无过度过滤），"
                "支持同一轮并行发起多个查询后再用 web_fetch 并行抓取详情。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "公开搜索关键词（2~300字符，不含私钥或内部标签）"},
                    "max_results": {"type": "integer", "minimum": 1, "maximum": 10, "description": "返回条数（默认6）"},
                    "engine": {
                        "type": "string",
                        "enum": ["auto", "edge", "tavily", "exa", "searxng", "yahoo", "so360", "duckduckgo"],
                        "description": "可选：指定搜索引擎（默认 auto）",
                    },
                },
                "required": ["query"],
            },
            read_only=True,
            is_terminal=False,
        ),
        handle_web_search,
    )

    # 2. web_fetch (read_only=True, per-host semaphore, SSRF public-IP + DNS pinning)
    async def _default_fetch(url: str, max_chars: int) -> dict[str, Any]:
        return await fetch_public_url(
            url,
            max_chars=max_chars,
            timeout_s=ws_cfg.timeout_s,
            proxy=ws_cfg.proxy,
        )

    async def handle_web_fetch(args: dict[str, Any], ctx: ToolContext) -> ToolExecutionResult:
        del ctx
        raw_url = str(args.get("url") or "").strip()
        max_chars = max(500, min(16000, int(args.get("max_chars") or 8000)))
        raw_render_js = args.get("render_js", False)
        render_js = (
            raw_render_js is True
            or (isinstance(raw_render_js, str) and raw_render_js.strip().lower() in {"1", "true", "yes"})
        )
        try:
            validated_url = validate_public_url(raw_url)
        except Exception as exc:
            code = getattr(exc, "code", None) or "url_blocked"
            return ToolExecutionResult(
                tool_call_id="",
                name="web_fetch",
                output=json.dumps(
                    {
                        "ok": False,
                        "url": raw_url,
                        "error": str(code),
                        "message": "Only public HTTP(S) URLs on port 80/443 are permitted.",
                    },
                    ensure_ascii=False,
                ),
                is_error=True,
            )

        host = (urlsplit(validated_url).hostname or "").lower()
        sem = limiter.semaphore_for(f"host:{host}")
        use_bridge_render = render_js and effective_bridge is not None and fetch_backend is None
        render_timeout = min(25.0, max(ws_cfg.timeout_s, 15.0))
        try:
            async with sem:
                if use_bridge_render:
                    doc = await effective_bridge.render_page(
                        validated_url,
                        max_chars=max_chars,
                        timeout_s=render_timeout,
                    )
                else:
                    fetcher = fetch_backend or _default_fetch
                    doc = await fetcher(validated_url, max_chars)
                    if (
                        not render_js
                        and effective_bridge is not None
                        and fetch_backend is None
                    ):
                        raw_content = str(doc.get("content") or "").strip()
                        low_content = raw_content.lower()
                        if len(raw_content) < 400 and any(
                            marker in low_content
                            for marker in (
                                "enable javascript",
                                "javascript is required",
                                "please turn javascript on",
                                "you need to enable javascript",
                            )
                        ):
                            try:
                                doc = await effective_bridge.render_page(
                                    validated_url,
                                    max_chars=max_chars,
                                    timeout_s=render_timeout,
                                )
                            except asyncio.CancelledError:
                                raise
                            except Exception as exc:
                                logger.debug("Auto JS-render fallback skipped for %s: %s", validated_url, exc)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            code = getattr(exc, "code", None) or type(exc).__name__
            return ToolExecutionResult(
                tool_call_id="",
                name="web_fetch",
                output=json.dumps(
                    {
                        "ok": False,
                        "url": validated_url,
                        "error": str(code),
                        "message": str(exc)[:240],
                    },
                    ensure_ascii=False,
                ),
                is_error=True,
            )

        out_payload: dict[str, Any] = {
            "ok": True,
            "url": doc.get("url") or validated_url,
            "title": str(doc.get("title") or ""),
            "content": str(doc.get("content") or "")[:max_chars],
            "links": list(doc.get("links") or [])[:12],
            "truncated": bool(doc.get("truncated", False)),
            "fetched_at": doc.get("fetched_at"),
        }
        if doc.get("rendered_js"):
            out_payload["rendered_js"] = True
        return ToolExecutionResult(
            tool_call_id="",
            name="web_fetch",
            output=json.dumps(out_payload, ensure_ascii=False),
            is_error=False,
        )

    registry.register(
        LLMToolSpec(
            name="web_fetch",
            description=(
                "抓取并提取单个公开网页的正文与标题（带 SSRF 公网与 DNS 校验及按域名并发控制，支持多网页并行抓取）。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "公开 HTTP(S) 网页地址"},
                    "max_chars": {"type": "integer", "minimum": 500, "maximum": 16000, "description": "最多返回正文字符数（默认8000）"},
                    "render_js": {"type": "boolean", "description": "可选：是否使用隔离本地浏览器渲染动态 JS 页面（默认 false）"},
                },
                "required": ["url"],
            },
            read_only=True,
            is_terminal=False,
        ),
        handle_web_fetch,
    )
