"""Tests for non-intrusive pull-based GitHub Releases update checker, GUI endpoints, and CLI."""

from __future__ import annotations

import asyncio
import json
import logging
import tomllib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

import fish_harness
from fish_harness.app import FishHarnessApp
from fish_harness.cli import main as cli_main
from fish_harness.config import ChatProviderConfig, EmbeddingProviderConfig, HarnessConfig
from fish_harness.gui.server import create_gui_app
from fish_harness.update_checker import (
    MAX_RELEASE_NOTES_CHARS,
    UPGRADE_COMMAND_DOCKER,
    UPGRADE_COMMAND_GIT,
    UpdateChecker,
    is_newer_version,
    normalize_version,
    parse_semver,
)


def test_version_sync_between_pyproject_and_package():
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    meta = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    assert meta["project"]["version"] == "0.3.1"
    assert fish_harness.__version__ == meta["project"]["version"]


def test_semver_parsing_and_comparison():
    assert parse_semver("v0.2.1") == (0, 2, 1, "")
    assert parse_semver("V1.10.3") == (1, 10, 3, "")
    assert parse_semver("0.2") == (0, 2, 0, "")
    assert parse_semver("v0.3.0-rc.1") == (0, 3, 0, "rc.1")
    assert parse_semver("not-a-version") is None
    assert normalize_version("v0.2.0") == "0.2.0"

    # Newer stable versions detected
    assert is_newer_version("v0.2.1", "0.2.0") is True
    assert is_newer_version("0.3.0", "v0.2.9") is True
    assert is_newer_version("1.0.0", "0.9.9") is True
    # Stable release supersedes matching local prerelease
    assert is_newer_version("v0.2.0", "0.2.0-rc.1") is True

    # Equal versions, downgrades, prereleases, and invalid tags ignored
    assert is_newer_version("v0.2.0", "0.2.0") is False
    assert is_newer_version("v0.1.9", "0.2.0") is False
    assert is_newer_version("0.1.0", "0.2.0") is False
    assert is_newer_version("v0.3.0-rc.1", "0.2.0") is False
    assert is_newer_version("v0.2.1-beta.2", "0.2.0") is False
    assert is_newer_version("draft-tag", "0.2.0") is False


@pytest.mark.asyncio
async def test_etag_caching_atomic_persistence_and_zero_telemetry_headers(tmp_path: Path):
    seen_headers: list[dict[str, str]] = []
    call_count = 0
    long_notes = "更新亮点：\n" + ("- 优化性能与缓存命中率。\n" * 120)
    assert len(long_notes) > MAX_RELEASE_NOTES_CHARS

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        seen_headers.append(dict(request.headers))
        assert request.method == "GET"
        assert str(request.url) == "https://api.github.com/repos/bianwuqiong/fish-harness/releases/latest"
        assert request.headers["user-agent"].startswith("FishHarness/")
        assert request.headers["accept"] == "application/vnd.github+json"
        # Ensure zero telemetry / personal data headers are ever transmitted
        for forbidden in ("x-qq", "x-bot-qq", "x-install-id", "x-client-id", "authorization", "cookie"):
            assert forbidden not in request.headers

        if request.headers.get("if-none-match") == 'W/"etag-v021"':
            return httpx.Response(304, headers={"ETag": 'W/"etag-v021"'})

        return httpx.Response(
            200,
            headers={"ETag": 'W/"etag-v021"'},
            json={
                "tag_name": "v0.2.1",
                "name": "v0.2.1 — Stability Patch",
                "html_url": "https://github.com/bianwuqiong/fish-harness/releases/tag/v0.2.1",
                "body": long_notes,
                "published_at": "2026-12-20T08:00:00Z",
                "draft": False,
                "prerelease": False,
            },
        )

    transport = httpx.MockTransport(handler)
    checker = UpdateChecker(
        data_dir=tmp_path,
        current_version="0.2.0",
        transport=transport,
    )

    st1 = await checker.check_now(force=True)
    assert call_count == 1
    assert st1.update_available is True
    assert st1.current_version == "0.2.0"
    assert st1.latest_version == "0.2.1"
    assert st1.release_name == "v0.2.1 — Stability Patch"
    assert st1.release_url == "https://github.com/bianwuqiong/fish-harness/releases/tag/v0.2.1"
    assert st1.published_at == "2026-12-20T08:00:00Z"
    assert st1.checked_from_cache is False
    assert st1.last_checked_at is not None
    assert len(st1.release_notes) <= MAX_RELEASE_NOTES_CHARS
    assert st1.release_notes.endswith("...")

    # Atomic persistence check (and no stray temp files left behind)
    state_file = tmp_path / "update_state.json"
    assert state_file.is_file()
    assert not list(tmp_path.glob("*.tmp"))
    persisted = json.loads(state_file.read_text(encoding="utf-8"))
    assert persisted["etag"] == 'W/"etag-v021"'
    assert persisted["latest_version"] == "0.2.1"
    assert persisted["dismissed_version"] == ""

    # Second check sends If-None-Match and preserves metadata on 304 Not Modified
    st2 = await checker.check_now(force=True)
    assert call_count == 2
    assert seen_headers[1].get("if-none-match") == 'W/"etag-v021"'
    assert st2.checked_from_cache is True
    assert st2.update_available is True
    assert st2.latest_version == "0.2.1"
    assert st2.release_url == "https://github.com/bianwuqiong/fish-harness/releases/tag/v0.2.1"
    assert st2.last_error is None

    # Reload from disk on a fresh instance with upgraded version -> update_available becomes False
    assert seen_headers[0]["user-agent"] == "FishHarness/0.2.0"
    upgraded = UpdateChecker(
        data_dir=tmp_path,
        current_version="0.2.1",
        transport=transport,
    )
    assert upgraded.get_status().latest_version == "0.2.1"
    assert upgraded.get_status().update_available is False
    st3 = await upgraded.check_now(force=True)
    assert seen_headers[2]["user-agent"] == "FishHarness/0.2.1"
    assert st3.checked_from_cache is True
    assert st3.update_available is False
    assert st3.last_error is None


@pytest.mark.asyncio
async def test_dismiss_version_hides_current_update_but_surfaces_newer_release(tmp_path: Path):
    release_payload = {
        "tag_name": "v0.2.1",
        "name": "v0.2.1",
        "html_url": "https://github.com/bianwuqiong/fish-harness/releases/tag/v0.2.1",
        "body": "Patch 1",
        "published_at": "2026-12-20T08:00:00Z",
        "draft": False,
        "prerelease": False,
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=release_payload)

    checker = UpdateChecker(
        data_dir=tmp_path,
        current_version="0.2.0",
        transport=httpx.MockTransport(handler),
    )

    st = await checker.check_now(force=True)
    assert st.update_available is True
    assert st.dismissed is False

    # Dismiss v0.2.1 (with v prefix normalized cleanly)
    st_dismissed = checker.dismiss_version("v0.2.1")
    assert st_dismissed.update_available is True
    assert st_dismissed.dismissed is True
    assert st_dismissed.dismissed_version == "0.2.1"

    # Fresh instance preserves dismissed state from update_state.json
    reloaded = UpdateChecker(
        data_dir=tmp_path,
        current_version="0.2.0",
        transport=httpx.MockTransport(handler),
    )
    assert reloaded.get_status().dismissed is True

    # Newer release v0.2.2 ships -> banner must reappear!
    release_payload = {
        "tag_name": "v0.2.2",
        "name": "v0.2.2",
        "html_url": "https://github.com/bianwuqiong/fish-harness/releases/tag/v0.2.2",
        "body": "Patch 2",
        "published_at": "2026-12-22T08:00:00Z",
        "draft": False,
        "prerelease": False,
    }
    st_newer = await reloaded.check_now(force=True)
    assert st_newer.latest_version == "0.2.2"
    assert st_newer.update_available is True
    assert st_newer.dismissed is False


@pytest.mark.asyncio
async def test_draft_prerelease_and_offline_timeout_resilience(tmp_path: Path):
    # 1. Draft / prerelease payloads are ignored
    def prerelease_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "tag_name": "v0.3.0-rc.1",
                "name": "v0.3.0 RC1",
                "html_url": "https://github.com/bianwuqiong/fish-harness/releases/tag/v0.3.0-rc.1",
                "body": "RC build",
                "draft": False,
                "prerelease": True,
            },
        )

    checker_pre = UpdateChecker(
        data_dir=tmp_path / "pre",
        current_version="0.2.0",
        transport=httpx.MockTransport(prerelease_handler),
    )
    st_pre = await checker_pre.check_now(force=True)
    assert st_pre.update_available is False
    assert st_pre.latest_version == ""
    assert st_pre.last_error is None

    # 2. Network timeout never raises and preserves cached status
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("simulated firewall timeout")

    checker_off = UpdateChecker(
        data_dir=tmp_path / "off",
        current_version="0.2.0",
        transport=httpx.MockTransport(timeout_handler),
    )
    st_off = await checker_off.check_now(force=True)
    assert st_off.update_available is False
    assert st_off.last_error == "network_error:ConnectTimeout"

    # 3. HTTP 500 never raises
    checker_500 = UpdateChecker(
        data_dir=tmp_path / "err500",
        current_version="0.2.0",
        transport=httpx.MockTransport(lambda _r: httpx.Response(500, text="boom")),
    )
    st_500 = await checker_500.check_now(force=True)
    assert st_500.update_available is False
    assert st_500.last_error == "http_500"


@pytest.mark.asyncio
async def test_background_loop_startup_info_log_and_clean_stop(tmp_path: Path, caplog):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "tag_name": "v0.2.5",
                "name": "v0.2.5",
                "html_url": "https://github.com/bianwuqiong/fish-harness/releases/tag/v0.2.5",
                "body": "New release",
                "draft": False,
                "prerelease": False,
            },
        )

    checker = UpdateChecker(
        data_dir=tmp_path,
        current_version="0.2.0",
        startup_delay_s=0.02,
        interval_hours=12.0,
        transport=httpx.MockTransport(handler),
    )

    with caplog.at_level(logging.INFO, logger="fish_harness.update_checker"):
        checker.start()
        for _ in range(50):
            if checker.get_status().latest_version == "0.2.5":
                break
            await asyncio.sleep(0.02)
        await checker.stop()

    assert checker.get_status().update_available is True
    info_msgs = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
    assert any("v0.2.5" in m and "v0.2.0" in m for m in info_msgs)


@pytest.mark.asyncio
async def test_gui_update_endpoints_banner_and_secret_scrubbing(tmp_path: Path):
    cfg = HarnessConfig(
        data_dir=tmp_path / "data",
        chat=ChatProviderConfig(api_key=SecretStr("SUPER_SECRET_CHAT_KEY_777")),
        embedding=EmbeddingProviderConfig(enabled=False),
    )
    cfg.ensure_runtime_dirs()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"ETag": '"etag-gui"'},
            json={
                "tag_name": "v0.2.3",
                "name": "v0.2.3 GUI Release",
                "html_url": "https://github.com/bianwuqiong/fish-harness/releases/tag/v0.2.3",
                "body": "Release notes echoing SUPER_SECRET_CHAT_KEY_777 should be scrubbed",
                "published_at": "2026-12-21T10:00:00Z",
                "draft": False,
                "prerelease": False,
            },
        )

    checker = UpdateChecker(
        data_dir=cfg.data_dir,
        current_version="0.2.0",
        transport=httpx.MockTransport(handler),
    )
    rt = SimpleNamespace(config=cfg, update_checker=checker)
    app = create_gui_app(rt, update_checker=checker)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:18002") as client:
        # Index HTML preserves all tabs, PR #2 settings, Sponsor modal, and adds update UI
        r_html = await client.get("/")
        assert r_html.status_code == 200
        html = r_html.text
        assert 'id="update-banner" class="update-banner" hidden' in html
        assert 'id="sys-update-card"' in html
        assert "立即检查更新" in html
        assert "复制升级命令" in html
        assert "忽略此版本" in html
        assert 'id="chat-edit" hidden' in html
        assert "支持项目" in html

        # Initial GET /api/update
        r_upd = await client.get("/api/update")
        assert r_upd.status_code == 200
        assert "charset=utf-8" in r_upd.headers["content-type"].lower()
        d0 = r_upd.json()
        assert d0["current_version"] == "0.2.0"
        assert d0["upgrade_command_git"] == UPGRADE_COMMAND_GIT
        assert d0["upgrade_command_docker"] == "git pull && docker compose up -d --build"
        assert d0["upgrade_command_docker"] == UPGRADE_COMMAND_DOCKER

        # POST /api/update/check
        r_chk = await client.post("/api/update/check", json={})
        assert r_chk.status_code == 200
        assert "charset=utf-8" in r_chk.headers["content-type"].lower()
        assert "SUPER_SECRET_CHAT_KEY_777" not in r_chk.text
        d1 = r_chk.json()
        assert d1["update_available"] is True
        assert d1["latest_version"] == "0.2.3"
        assert d1["dismissed"] is False
        assert "***REDACTED***" in d1["release_notes"]

        # GET /api/status includes compact update summary
        r_st = await client.get("/api/status")
        assert r_st.status_code == 200
        st_data = r_st.json()
        assert st_data["version"] == "0.3.1"
        assert st_data["update"]["update_available"] is True
        assert st_data["update"]["latest_version"] == "0.2.3"
        assert st_data["update"]["dismissed"] is False

        # POST /api/update/dismiss
        r_dis = await client.post("/api/update/dismiss", json={"version": "v0.2.3"})
        assert r_dis.status_code == 200
        d2 = r_dis.json()
        assert d2["dismissed"] is True
        assert d2["dismissed_version"] == "0.2.3"

    # Graceful fallback when update_checker is omitted on runtime
    app_plain = create_gui_app(SimpleNamespace(config=cfg))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app_plain),
        base_url="http://127.0.0.1:18002",
    ) as client:
        st_plain = (await client.get("/api/status")).json()
        assert st_plain["update"] is None
        upd_plain = (await client.get("/api/update")).json()
        assert upd_plain["current_version"] == "0.3.1"
        assert upd_plain["update_available"] is False


def test_cli_check_update_json_and_text(tmp_path: Path, monkeypatch, capsys):
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(
        f'[storage]\ndata_dir = "{(tmp_path / "data").as_posix()}"\n',
        encoding="utf-8",
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"ETag": '"etag-cli"'},
            json={
                "tag_name": "v0.3.4",
                "name": "v0.3.4 — CLI Test Release",
                "html_url": "https://github.com/bianwuqiong/fish-harness/releases/tag/v0.3.4",
                "body": "- Feature A\n- Fix B",
                "published_at": "2026-12-23T09:00:00Z",
                "draft": False,
                "prerelease": False,
            },
        )

    real_cls = UpdateChecker

    def _mock_factory(*args: Any, **kwargs: Any) -> UpdateChecker:
        kwargs["transport"] = httpx.MockTransport(handler)
        return real_cls(*args, **kwargs)

    monkeypatch.setattr("fish_harness.update_checker.UpdateChecker", _mock_factory)

    rc = cli_main(["check-update", "--config", str(cfg_path), "--json"])
    assert rc == 0
    out_json = json.loads(capsys.readouterr().out)
    assert out_json["current_version"] == "0.3.1"
    assert out_json["latest_version"] == "0.3.4"
    assert out_json["update_available"] is True
    assert out_json["upgrade_command_git"] == UPGRADE_COMMAND_GIT
    assert out_json["upgrade_command_docker"] == "git pull && docker compose up -d --build"
    assert out_json["upgrade_command_docker"] == UPGRADE_COMMAND_DOCKER

    rc2 = cli_main(["check-update", "--config", str(cfg_path)])
    assert rc2 == 0
    out_text = capsys.readouterr().out
    assert "v0.3.1" in out_text
    assert "v0.3.4" in out_text
    assert "https://github.com/bianwuqiong/fish-harness/releases/tag/v0.3.4" in out_text
    assert UPGRADE_COMMAND_GIT in out_text
    assert UPGRADE_COMMAND_DOCKER in out_text


@pytest.mark.asyncio
async def test_zero_qq_onebot_calls_during_update_checks(tmp_path: Path):
    # Static invariant: update_checker.py never imports or references OneBot / QQ messaging
    src = (Path(__file__).resolve().parents[1] / "fish_harness" / "update_checker.py").read_text(encoding="utf-8")
    assert "fish_harness.onebot" not in src
    assert "send_private_msg" not in src
    assert "send_group_msg" not in src
    assert "deliver_bubble" not in src

    # Runtime invariant: FishHarnessApp update lifecycle and API calls invoke ZERO OneBot / delivery methods
    cfg = HarnessConfig(
        data_dir=tmp_path / "data",
        outbound_enabled=True,
        embedding=EmbeddingProviderConfig(enabled=False),
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "tag_name": "v0.9.0",
                "name": "v0.9.0 Major Update",
                "html_url": "https://github.com/bianwuqiong/fish-harness/releases/tag/v0.9.0",
                "body": "Major update available",
                "draft": False,
                "prerelease": False,
            },
        )

    checker = UpdateChecker(
        data_dir=cfg.data_dir,
        current_version="0.2.0",
        startup_delay_s=0.01,
        transport=httpx.MockTransport(handler),
    )
    app = FishHarnessApp(
        cfg,
        enable_onebot=False,
        enable_sleep_time=False,
        update_checker=checker,
    )

    qq_calls: list[str] = []

    class _SpyGateway:
        async def start(self) -> None:
            return None

        async def stop(self) -> None:
            return None

        async def deliver_bubble(self, *args: Any, **kwargs: Any) -> Any:
            qq_calls.append("deliver_bubble")
            raise AssertionError("Update checker must NEVER call OneBot deliver_bubble!")

        async def deliver_forward_bubbles(self, *args: Any, **kwargs: Any) -> Any:
            qq_calls.append("deliver_forward_bubbles")
            raise AssertionError("Update checker must NEVER call OneBot deliver_forward_bubbles!")

        def status_snapshot(self) -> dict[str, Any]:
            return {"connected": False}

    app.onebot_gateway = _SpyGateway()  # type: ignore[assignment]
    try:
        await app.start()
        for _ in range(50):
            if app.update_checker.get_status().latest_version == "0.9.0":
                break
            await asyncio.sleep(0.02)

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app.gui_app),
            base_url="http://127.0.0.1:18002",
        ) as client:
            r1 = await client.post("/api/update/check", json={})
            assert r1.status_code == 200
            assert r1.json()["update_available"] is True
            r2 = await client.post("/api/update/dismiss", json={"version": "0.9.0"})
            assert r2.status_code == 200
            assert r2.json()["dismissed"] is True

        assert qq_calls == []
    finally:
        await app.stop()
