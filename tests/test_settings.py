import asyncio
import sys
import time
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from fish_harness import cli
from fish_harness.config import HarnessConfig
from fish_harness.gui.server import create_gui_app
from fish_harness.gui.settings import register_settings


@pytest.mark.parametrize("initial", ["", '[chat]\nmodel = "old"\napi_key = "old-secret"\n'])
def test_settings(tmp_path, monkeypatch, initial):
    path = tmp_path / "custom.toml"
    path.write_text("# keep comment\n" + initial)
    app = FastAPI()
    cfg = HarnessConfig.load(path)
    monkeypatch.delenv("FISH_GUI_EDIT_TOKEN", raising=False)
    register_settings(app, cfg)
    client = TestClient(app, base_url="http://localhost:18002", client=("127.0.0.1", 4567))
    read, save = "/api/settings/read", "/api/settings/save"
    assert client.post(read, json={}).status_code == 404
    token = "a" * 40
    monkeypatch.setenv("FISH_GUI_EDIT_TOKEN", token)
    register_settings(app, cfg)
    assert client.post(read, json={}).status_code == 403
    client.headers.update({"Origin": "http://localhost:18002", "Authorization": "Bearer " + token})
    assert client.post(read, json={}, headers={"Origin": "http://example.org"}).status_code == 403
    response = client.post(read, json={})
    assert "old-secret" not in response.text
    data = response.json()
    data.pop("has_key")
    data.update(model="new", api_key="", persona_core="鱼" * 1200)
    assert client.post(save, json=dict(data, persona_core="鱼" * 9000)).status_code == 422
    assert client.post(save, json=dict(data, base_url="https://other.test")).status_code == 422
    assert client.post(save, json=data).status_code == 200
    assert client.post(save, json=data).status_code == 409
    loaded = HarnessConfig.load(path)
    assert loaded.chat.model == "new"
    assert loaded.chat.get_api_key() == cfg.chat.get_api_key()
    assert loaded.persona_core == data["persona_core"]
    assert "# keep comment" in path.read_text(encoding="utf8")
    data.update(revision=client.post(read, json={}).json()["revision"],
                api_key="new-secret", base_url="https://other.test/v1")
    assert client.post(save, json=data).status_code == 200
    assert HarnessConfig.load(path).chat.get_api_key() == "new-secret"
    assert "new-secret" not in client.post(read, json={}).text


def test_restart(tmp_path, monkeypatch):
    path = tmp_path / "config.toml"
    path.write_text("")
    app = FastAPI()
    token = "b" * 40
    monkeypatch.setenv("FISH_GUI_EDIT_TOKEN", token)
    register_settings(app, HarnessConfig.load(path))
    host = "http://localhost:18002"
    calls = []
    with TestClient(app, base_url=host, client=("127.0.0.1", 4567)) as client:
        restart = "/api/settings/restart"
        instance = client.get("/api/settings-instance").json()
        assert not instance["can_restart"]
        assert client.post(restart, json={}).status_code == 403
        client.headers.update({"Origin": host, "Authorization": "Bearer " + token})
        app.state.request_restart = lambda: calls.append(True)
        assert client.post(restart, json={}).status_code == 409
        client.headers.update({"X-Confirm-Restart": instance["instance"]})
        path.write_text("[")
        assert client.post(restart, json={}).status_code == 422
        path.write_text("")
        assert client.post(restart, json={}).status_code == 202
        assert client.post(restart, json={}).status_code == 409
        time.sleep(0.8)
        assert calls == [True]


@pytest.fixture
def editor(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in ("DEEPSEEK_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    path = tmp_path / "config.toml"
    path.write_text("")
    token = "t" * 32
    monkeypatch.setenv("FISH_GUI_EDIT_TOKEN", token)
    host = "http://localhost:18002"
    app = create_gui_app(SimpleNamespace(config=HarnessConfig.load(path)))
    with TestClient(app, base_url=host, client=("127.0.0.1", 4567)) as client:
        client.headers.update({"Origin": host, "Authorization": "Bearer " + token})
        yield client, path


def editable(client):
    res = client.post("/api/settings/read", json={})
    assert res.status_code == 200
    data = res.json()
    data.pop("has_key")
    return dict(data, api_key="")


@pytest.mark.parametrize("mode", ["unset", "short", "public", "no_file"])
def test_disabled_without_tomlkit(tmp_path, monkeypatch, mode):
    path = tmp_path / "config.toml"
    path.write_text("")
    cfg = HarnessConfig() if mode == "no_file" else HarnessConfig.load(path)
    if mode == "public":
        cfg.gui.host = "0.0.0.0"
    monkeypatch.setenv("FISH_GUI_EDIT_TOKEN", {"unset": "", "short": "x"*31}.get(mode, "x"*32))
    monkeypatch.setitem(sys.modules, "tomlkit", None)
    monkeypatch.delitem(sys.modules, "fish_harness.gui.settings", raising=False)
    app = create_gui_app(SimpleNamespace(config=cfg))
    with TestClient(app) as client:
        page = client.get("/").text
        assert 'id="chat-edit" hidden' in page
        assert "[hidden] { display: none !important; }" in page
        assert client.post("/api/settings/read", json={}).status_code == 404


def test_empty_persona_and_env_secret(editor):
    client, path = editor
    path.write_text('[bot]\npersona_core = ""\n')
    secret = "example-only-env-key"
    path.with_name(".env").write_text("DEEPSEEK_API_KEY=" + secret)
    assert HarnessConfig.load(path).chat.get_api_key() == secret
    data = editable(client)
    assert data["persona_core"] == HarnessConfig.load(path).persona_core
    assert secret not in str(data)
    assert client.post("/api/settings/save", json=dict(data, model="new")).status_code == 200
    assert secret not in path.read_text(encoding="utf8")
    assert "api_key" not in tomllib.loads(path.read_text(encoding="utf8"))["chat"]


def test_full_example_roundtrip(editor):
    client, path = editor
    page = client.get("/").text
    assert 'id="chat-edit">' in page and 'id="edit-restart" hidden' in page
    path.write_bytes((Path(__file__).resolve().parents[1] / "config.example.toml").read_bytes())
    expected = tomllib.loads(path.read_text(encoding="utf8"))
    data = editable(client)
    expected["chat"]["model"] = "new"
    assert client.post("/api/settings/save", json=dict(data, model="new")).status_code == 200
    assert tomllib.loads(path.read_text(encoding="utf8")) == expected


def test_duplicate_keys(editor):
    client, path = editor
    data = editable(client)
    path.write_text('[chat]\nmodel="a"\nmodel="b"')
    for action in ("read", "save"):
        assert client.post("/api/settings/" + action, json=data).status_code == 422


@pytest.mark.parametrize("name,value", [
    ("model", "a\nb"), ("model", "x\r"), ("model", "a"*257),
    ("api_key", "k"*4097), ("base_url", "https://example.org/" + "a"*2048),
    ("persona_core", "鱼"*25 + "\x00"), ("persona_core", "鱼"*25 + "\x1b"),
    ("persona_core", "鱼"*25 + "\x7f"),
])
def test_invalid_fields(editor, name, value):
    client, path = editor
    data = editable(client)
    data["api_key"] = "example-key"
    data[name] = value
    assert client.post("/api/settings/save", json=data).status_code == 422
    assert path.read_bytes() == b""


def test_valid_limits(editor):
    client, _ = editor
    data = dict(editable(client), model="m"*256, persona_core="鱼"*25 + "\n\t你好",
                api_key="k"*4096, base_url="https://example.org/".ljust(2048, "a"))
    assert client.post("/api/settings/save", json=data).status_code == 200


@pytest.mark.parametrize("stopping,code", [(False, 75), (True, 0)])
async def test_restart_during_shutdown(tmp_path, monkeypatch, stopping, code):
    class FakeApp:
        def __init__(self, *args, **kwargs):
            self.gui_app = FastAPI()
            self._uvicorn_server = None

        async def serve_forever(self, *, stop_event):
            if stopping:
                stop_event.set()
            self.gui_app.state.request_restart()
            assert stop_event.is_set()

        async def stop(self):
            pass

    loop = asyncio.get_running_loop()
    monkeypatch.setattr(loop, "add_signal_handler", lambda *args: None)
    monkeypatch.setattr(loop, "set_exception_handler", lambda *args: None)
    monkeypatch.setattr("fish_harness.app.FishHarnessApp", FakeApp)
    monkeypatch.setenv("FISH_GUI_RESTART", "systemd")
    path = tmp_path / "config.toml"
    path.write_text("")
    args = cli.build_parser().parse_args(["run", "--config", str(path)])
    assert await cli._serve_app(args) == code
