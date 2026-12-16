"""Opt-in, local-only editor for the next startup."""

import asyncio
import hashlib
import os
import secrets
import tempfile
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import AnyHttpUrl

from fish_harness.config import HarnessConfig


def authorize(request: Request, token: str) -> None:
    host = request.headers.get("host", "")
    if (request.client is None or request.client.host not in ("127.0.0.1", "::1")
            or request.url.hostname not in ("localhost", "127.0.0.1", "::1")
            or request.headers.get("origin") != f"{request.url.scheme}://{host}"
            or request.headers.get("content-type") != "application/json"
            or not secrets.compare_digest(request.headers.get("authorization", "").encode(),
                                          f"Bearer {token}".encode())):
        raise HTTPException(403, "仅允许本机同源访问，请检查管理令牌")


def replace_file(path: Path, data: bytes, before: bytes) -> None:
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        if path.read_bytes() != before:
            raise HTTPException(409, "配置已变化，请重新读取")
        os.replace(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def register_settings(app: FastAPI, config: HarnessConfig) -> None:
    token = os.getenv("FISH_GUI_EDIT_TOKEN", "").strip()
    path = config._source_path
    if not path or len(token) < 32 or config.gui_host not in ("127.0.0.1", "::1", "localhost"):
        return

    # An in-place upgrade without refreshed dependencies must still start the GUI.
    import tomlkit
    from tomlkit.exceptions import TOMLKitError

    app.state.settings_enabled = True
    instance = secrets.token_hex(12)
    pending = False

    @app.get("/api/settings-instance", include_in_schema=False)
    async def settings_instance():
        return JSONResponse(
            {"instance": instance, "can_restart": hasattr(app.state, "request_restart")},
            headers={"Cache-Control": "no-store"},
        )

    @app.post("/api/settings/{action}", include_in_schema=False)
    async def settings(action: str, request: Request):
        authorize(request, token)
        nonlocal pending
        if pending:
            raise HTTPException(409, "服务正在重启")
        if action == "restart":
            callback = getattr(app.state, "request_restart", None)
            if not callback or request.headers.get("x-confirm-restart") != instance:
                raise HTTPException(409, "重启未启用或服务已更新，请刷新页面")
            try:
                HarnessConfig.load(path)
            except Exception:
                raise HTTPException(422, "配置无法加载，取消重启") from None
            pending = True
            asyncio.get_running_loop().call_later(0.5, callback)
            return JSONResponse({"accepted": True}, status_code=202)
        if action not in ("read", "save"):
            raise HTTPException(404)
        try:
            body = await request.json()
            if pending:
                raise HTTPException(409, "服务正在重启")
            if not isinstance(body, dict):
                raise ValueError
            original = path.read_bytes()
            doc = tomlkit.parse(original.decode())
            cfg = HarnessConfig.load(path)
            if action == "save":
                if body.pop("revision") != hashlib.sha256(original).hexdigest():
                    raise HTTPException(409, "配置已变化，请重新读取")
                if set(body) != {"model", "base_url", "api_key", "persona_core"}:
                    raise ValueError
                # Validate raw strings before strip() can hide a trailing control character.
                for name, limit in (("model", 256), ("base_url", 2048), ("api_key", 4096)):
                    value = body[name]
                    if not isinstance(value, str) or len(value) > limit or not value.isprintable():
                        raise HTTPException(422, f"{name} 须为单行可打印文本，最多 {limit} 字符")
                raw = body["persona_core"]
                if not isinstance(raw, str) or any(
                    (ord(ch) < 32 and ch not in "\n\t") or ord(ch) == 127 for ch in raw
                ):
                    raise HTTPException(422, "人格含非法控制字符，仅支持换行和制表符")
                model = body["model"].strip()
                url = body["base_url"].strip()
                key = body["api_key"].strip()
                persona = raw.strip()
                if not model or not 20 <= len(persona) <= 8192 or not url:
                    raise ValueError
                if key and (not key.isascii() or not key.isprintable()):
                    raise ValueError
                if url != cfg.chat.base_url:
                    parsed = AnyHttpUrl(url)
                    if (parsed.scheme != "https" or parsed.username or parsed.password
                            or parsed.query or parsed.fragment or not key):
                        raise HTTPException(422, "更换地址需使用 HTTPS、无凭据或参数，并填写新密钥")
                chat = doc.setdefault("chat", tomlkit.table())
                chat["model"] = model
                chat["base_url"] = url
                if key:
                    chat["api_key"] = key
                doc.setdefault("bot", tomlkit.table())["persona_core"] = persona
                data = tomlkit.dumps(doc).encode()
                checked = HarnessConfig.model_validate(tomlkit.parse(data.decode()).unwrap())
                if checked.persona_core != persona:
                    raise HTTPException(422, "人格会被截断或替换，请检查长度和旧版标记")
                if key and checked.chat.get_api_key() != key:
                    raise ValueError
                if checked.chat.model != model or checked.chat.base_url != url:
                    raise ValueError
                replace_file(path, data, original)
                return JSONResponse({"restart_required": True})
            return JSONResponse({
                "revision": hashlib.sha256(original).hexdigest(),
                "model": cfg.chat.model,
                "base_url": cfg.chat.base_url,
                "persona_core": doc.get("bot", {}).get("persona_core") or cfg.persona_core,
                "has_key": cfg.chat.has_key,
            }, headers={"Cache-Control": "no-store"})
        except HTTPException:
            raise
        except OSError:
            raise HTTPException(500, "无法读写配置文件") from None
        except (TOMLKitError, ValueError, TypeError, KeyError, AttributeError):
            raise HTTPException(422, "配置格式错误，未保存") from None
