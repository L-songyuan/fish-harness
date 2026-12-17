"""Command-line interface for FishHarness (`fish-harness`)."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import logging.handlers
import os
import signal
import sys
from pathlib import Path
from typing import Any, Sequence

from fish_harness.config import HarnessConfig


def _configure_environment() -> None:
    """Ensure UTF-8 output on Windows and keep loopback addresses off inherited proxies."""
    os.environ.setdefault("PYTHONUTF8", "1")
    existing_no_proxy = os.environ.get("NO_PROXY", "")
    parts = [p.strip() for p in existing_no_proxy.split(",") if p.strip()]
    for host in ("127.0.0.1", "localhost"):
        if host not in parts:
            parts.append(host)
    os.environ["NO_PROXY"] = ",".join(parts)

    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


class _HandlerStreamProxy:
    """Route headless stdout/stderr writes through a single RotatingFileHandler stream."""

    encoding = "utf-8"
    errors = "replace"

    def __init__(self, handler: logging.handlers.RotatingFileHandler) -> None:
        self._handler = handler

    def write(self, data: str) -> int:
        if not data:
            return 0
        self._handler.acquire()
        try:
            stream = self._handler.stream
            if stream is None or getattr(stream, "closed", False):
                return 0
            written = stream.write(data)
            stream.flush()
            return written
        except ValueError:
            return 0
        finally:
            self._handler.release()

    def flush(self) -> None:
        self._handler.acquire()
        try:
            stream = self._handler.stream
            if stream is not None and not getattr(stream, "closed", False):
                stream.flush()
        except ValueError:
            pass
        finally:
            self._handler.release()

    def isatty(self) -> bool:
        return False


def _configure_logging(
    level_name: str = "INFO",
    *,
    verbose: bool = False,
    log_file: str = "",
    default_headless_log: Path | None = None,
) -> None:
    level = logging.DEBUG if verbose else getattr(logging, str(level_name or "INFO").upper(), logging.INFO)
    headless = sys.stdout is None or sys.stderr is None
    handlers: list[logging.Handler] = []
    target_log: Path | None = None
    if str(log_file or "").strip():
        target_log = Path(str(log_file).strip())
    elif headless:
        target_log = default_headless_log or (Path.cwd() / "data" / "harness.log")

    if target_log is not None:
        target_log.parent.mkdir(parents=True, exist_ok=True)
        rotating_handler = logging.handlers.RotatingFileHandler(
            target_log,
            maxBytes=10 * 1024 * 1024,
            backupCount=5,
            encoding="utf-8",
        )
        handlers.append(rotating_handler)
        if headless:
            proxy = _HandlerStreamProxy(rotating_handler)
            if sys.stdout is None:
                sys.stdout = proxy  # type: ignore[assignment]
            if sys.stderr is None:
                sys.stderr = proxy  # type: ignore[assignment]

    if not headless and sys.stderr is not None:
        handlers.append(logging.StreamHandler(sys.stderr))

    logging.basicConfig(
        level=level,
        format="%(asctime)s.%(msecs)03d | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers or None,
        force=True,
    )
    # Keep verbose HTTP/MCP client debug/info traces from cluttering logs or risking header leakage.
    for noisy in ("httpx", "httpcore", "mcp", "mcp.client", "mcp.client.streamable_http"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    def _excepthook(exc_type: type[BaseException], exc_value: BaseException, exc_tb: Any) -> None:
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_value, exc_tb)
            return
        logging.getLogger("fish_harness.cli").critical(
            "Uncaught top-level exception",
            exc_info=(exc_type, exc_value, exc_tb),
        )

    sys.excepthook = _excepthook


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fish-harness",
        description="FishHarness — single-brain QQ / OneBot v11 AI agent harness",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging")
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Logging verbosity (default: INFO)",
    )
    parser.add_argument(
        "--log-file",
        default="",
        help="Optional UTF-8 rotating log file path (auto-used when running headless via pythonw)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. run
    p_run = sub.add_parser("run", help="Start FishHarness runtime and Local Web GUI")
    p_run.add_argument("--config", type=Path, default=None, help="Path to config.toml (or FISH_HARNESS_CONFIG)")
    mode_group = p_run.add_mutually_exclusive_group()
    mode_group.add_argument("--live", action="store_true", help="Enable live OneBot outbound delivery")
    mode_group.add_argument("--shadow", action="store_true", help="Force read-only shadow mode (default)")
    p_run.add_argument("--no-onebot", action="store_true", help="Run GUI/sandbox locally without OneBot WebSocket")
    p_run.add_argument("--no-sleep-time", action="store_true", help="Disable background Sleep-Time consolidation")
    p_run.add_argument("--host", type=str, default=None, help="Override GUI bind host (default: 127.0.0.1)")
    p_run.add_argument("--port", type=int, default=None, help="Override GUI bind port (default: 18002)")
    p_run.add_argument(
        "--log-level",
        default=argparse.SUPPRESS,
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Logging verbosity override for run subcommand",
    )
    p_run.add_argument(
        "--log-file",
        default=argparse.SUPPRESS,
        help="Optional UTF-8 rotating log file path override for run subcommand",
    )

    # 2. init
    p_init = sub.add_parser("init", help="Generate a starter config.toml template")
    p_init.add_argument("--output", type=Path, default=Path("config.toml"), help="Destination config file path")
    p_init.add_argument("--force", action="store_true", help="Overwrite an existing config file")

    # 3. migrate-maibot
    p_mig = sub.add_parser("migrate-maibot", help="Import memory, profiles, and emojis read-only from MaiBot / A_Memorix")
    p_mig.add_argument("--maibot-dir", type=Path, default=None, help="Path to MaiBot runtime directory")
    p_mig.add_argument("--db-path", type=Path, default=None, help="Explicit path to MaiBot.db")
    p_mig.add_argument("--memorix-dir", type=Path, default=None, help="Explicit path to A_Memorix data directory")
    p_mig.add_argument("--config", type=Path, default=None, help="Path to FishHarness config.toml")
    p_mig.add_argument("--no-copy-emojis", action="store_true", help="Skip importing emoji binary files")

    # 4. replay
    p_rep = sub.add_parser("replay", help="Export datasets or run shadow replay evaluations")
    rep_sub = p_rep.add_subparsers(dest="replay_command", required=True)

    p_rep_exp = rep_sub.add_parser("export", help="Export stratified replay dataset read-only from MaiBot.db")
    p_rep_exp.add_argument("--db-path", type=Path, required=True, help="Path to source MaiBot.db")
    p_rep_exp.add_argument("--maibot-dir", type=Path, default=None, help="Optional root dir for resolving media")
    p_rep_exp.add_argument("--config", type=Path, default=None, help="Optional config.toml path")
    p_rep_exp.add_argument("--per-category", type=int, default=6)
    p_rep_exp.add_argument("--context-window", type=int, default=8)
    p_rep_exp.add_argument("--redact", action="store_true", help="Redact nicknames and group cards")
    p_rep_exp.add_argument("--output", type=Path, required=True, help="Output JSON dataset path")

    p_rep_run = rep_sub.add_parser("run", help="Run isolated shadow replay on an exported dataset")
    p_rep_run.add_argument("--dataset", type=Path, required=True, help="Input JSON dataset path")
    p_rep_run.add_argument("--config", type=Path, default=None, help="Optional config.toml path")
    p_rep_run.add_argument("--mode", choices=["mock", "live"], default="mock")
    p_rep_run.add_argument("--limit", type=int, default=None)
    p_rep_run.add_argument("--maibot-dir", type=Path, default=None, help="Optional MaiBot dir to seed memory")
    p_rep_run.add_argument("--output", type=Path, default=None, help="Optional output scorecard JSON path")

    # 5. diagnose
    p_diag = sub.add_parser(
        "diagnose",
        help="Run zero-LLM Harness telemetry diagnostics, optional LLM review, and regression mining",
    )
    p_diag.add_argument("--config", type=Path, default=None, help="Path to config.toml (or FISH_HARNESS_CONFIG)")
    p_diag.add_argument("--db-path", type=Path, default=None, help="Explicit path to harness.db")
    p_diag.add_argument("--hours", type=float, default=24.0, help="Lookback window in hours (default: 24)")
    p_diag.add_argument("--session", type=str, default=None, help="Optional canonical session_key filter")
    p_diag.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON report instead of Markdown")
    p_diag.add_argument("--output", type=Path, default=None, help="Optional file path to save the rendered report")
    p_diag.add_argument("--llm-review", action="store_true", help="Run optional background LLM review over the report")
    p_diag.add_argument(
        "--export-regressions",
        type=Path,
        default=None,
        help="Optional output path to export mined ReplayDataset regression JSON",
    )
    p_diag.add_argument(
        "--no-redact",
        action="store_true",
        help="Disable PII redaction for --llm-review and --export-regressions (not recommended for sharing)",
    )

    # 6. check-update
    p_upd = sub.add_parser(
        "check-update",
        help="Check GitHub Releases for newer FishHarness versions (pull-only, zero telemetry)",
    )
    p_upd.add_argument("--config", type=Path, default=None, help="Path to config.toml (or FISH_HARNESS_CONFIG)")
    p_upd.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON update status")

    return parser


def _cmd_init(args: argparse.Namespace) -> int:
    dest = Path(args.output)
    if dest.exists() and not args.force:
        print(f"Refusing to overwrite existing file: {dest} (use --force to overwrite)", file=sys.stderr)
        return 1
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(HarnessConfig.render_starter_toml(), encoding="utf-8")
    print(f"Created starter configuration at {dest}")
    return 0


def _cmd_migrate_maibot(args: argparse.Namespace) -> int:
    if args.maibot_dir is None and args.db_path is None and args.memorix_dir is None:
        print("Error: specify --maibot-dir, --db-path, or --memorix-dir", file=sys.stderr)
        return 2

    from fish_harness.importers.maibot import migrate_from_maibot
    from fish_harness.store.db import HarnessDB
    from fish_harness.store.emoji_store import EmojiStore

    cfg = HarnessConfig.load(config_path=args.config)
    cfg.ensure_runtime_dirs()
    with HarnessDB(cfg.db_path) as db:
        emoji_store = EmojiStore(db, cfg.emoji_dir)
        report = migrate_from_maibot(
            db,
            emoji_store,
            maibot_dir=args.maibot_dir,
            db_path=args.db_path,
            memorix_dir=args.memorix_dir,
            copy_emojis=not args.no_copy_emojis,
        )
    print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    return 0


def _cmd_replay(args: argparse.Namespace) -> int:
    from fish_harness.replay import ReplayDataset, ShadowReplayRunner, export_replay_dataset

    cfg = HarnessConfig.load(config_path=args.config, outbound_enabled=False)
    if args.replay_command == "export":
        ds = export_replay_dataset(
            cfg,
            db_path=args.db_path,
            maibot_root=args.maibot_dir,
            per_category=args.per_category,
            context_window=args.context_window,
            redact=args.redact,
        )
        ds.save(args.output)
        print(json.dumps({"exported": len(ds.scenarios), "categories": ds.category_counts}, ensure_ascii=False))
        return 0

    if args.replay_command == "run":
        ds = ReplayDataset.load(args.dataset)
        runner = ShadowReplayRunner(cfg, mode=args.mode, max_concurrency=1)
        scorecard = asyncio.run(runner.run(ds, limit=args.limit, seed_from_maibot_dir=args.maibot_dir))
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(scorecard.model_dump_json(indent=2), encoding="utf-8")
        print(scorecard.to_markdown_summary())
        return 0 if scorecard.total_invariant_violations == 0 else 1

    return 2


def _cmd_diagnose(args: argparse.Namespace) -> int:
    from fish_harness.diagnostics import (
        HarnessDiagnosticsAnalyzer,
        mine_regression_cases,
        run_llm_review,
    )
    from fish_harness.llm.provider import DeepSeekProvider
    from fish_harness.llm.scheduler import ProviderConcurrencyScheduler
    from fish_harness.store.db import HarnessDB

    cfg = HarnessConfig.load(config_path=args.config)
    db_path = Path(args.db_path) if args.db_path is not None else cfg.db_path
    if not db_path.exists():
        print(f"Error: database file not found: {db_path}", file=sys.stderr)
        return 1

    redact = not bool(args.no_redact)
    llm_review_text = ""
    regressions_exported: dict[str, Any] | None = None

    with HarnessDB(db_path) as db:
        analyzer = HarnessDiagnosticsAnalyzer(db)
        report = analyzer.analyze(hours=float(args.hours), session_key=args.session or None)

        if args.llm_review:
            sched = ProviderConcurrencyScheduler(
                max_concurrency=cfg.effective_max_concurrency,
                default_provider_key=cfg.chat_scheduler_key,
            )
            provider = DeepSeekProvider(
                cfg.chat,
                sched,
                provider_key=cfg.chat_scheduler_key,
                first_chunk_timeout_s=cfg.llm_first_chunk_timeout_s,
                total_timeout_s=cfg.llm_total_timeout_s,
            )

            async def _run_review() -> str:
                try:
                    return await run_llm_review(report, provider, redact=redact)
                finally:
                    await provider.aclose()

            llm_review_text = asyncio.run(_run_review())

        if args.export_regressions is not None:
            mined = mine_regression_cases(
                db,
                hours=float(args.hours),
                limit=30,
                redact=redact,
                session_key=args.session or None,
            )
            reg_path = Path(args.export_regressions)
            reg_path.parent.mkdir(parents=True, exist_ok=True)
            reg_path.write_text(json.dumps(mined, ensure_ascii=False, indent=2), encoding="utf-8")
            regressions_exported = {
                "path": str(reg_path),
                "scenarios": len(mined.get("scenarios") or []),
                "redacted": redact,
            }

    if args.as_json:
        out_payload = report.to_dict()
        if llm_review_text:
            out_payload["llm_review"] = llm_review_text
        if regressions_exported is not None:
            out_payload["regressions_exported"] = regressions_exported
        rendered = json.dumps(out_payload, ensure_ascii=False, indent=2)
    else:
        rendered = report.to_markdown()
        if llm_review_text:
            rendered = f"{rendered}\n\n## LLM Diagnostics Review\n\n{llm_review_text}\n"
        if regressions_exported is not None:
            rendered = (
                f"{rendered}\n\n> Exported {regressions_exported['scenarios']} regression scenario(s) "
                f"to `{regressions_exported['path']}` (redacted={regressions_exported['redacted']}).\n"
            )

    if args.output is not None:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered, encoding="utf-8")

    print(rendered)
    return 0


def _cmd_check_update(args: argparse.Namespace) -> int:
    from fish_harness.update_checker import UpdateChecker

    cfg = HarnessConfig.load(config_path=args.config)
    checker = UpdateChecker(
        data_dir=cfg.data_dir,
        enabled=True,
        interval_hours=float(cfg.update_check_interval_hours),
        repo=str(cfg.update_check_repo),
        proxy=str(cfg.web_search.proxy or ""),
    )
    status = asyncio.run(checker.check_now(force=True))
    if args.as_json:
        print(json.dumps(status.to_api_dict(), ensure_ascii=False, indent=2))
        return 0

    lines = [
        f"FishHarness Update Check ({status.repo})",
        f"  Current version : v{status.current_version}",
    ]
    if status.latest_version:
        rel_title = (
            f" ({status.release_name})"
            if status.release_name and status.release_name != f"v{status.latest_version}"
            else ""
        )
        lines.append(f"  Latest release  : v{status.latest_version}{rel_title}")
    else:
        lines.append("  Latest release  : unavailable")
    if status.published_at:
        lines.append(f"  Published at    : {status.published_at}")
    if status.last_error:
        lines.append(f"  Status          : Check failed ({status.last_error})")
    elif status.update_available:
        lines.append(f"  Status          : Update available! (v{status.current_version} -> v{status.latest_version})")
    else:
        lines.append("  Status          : Up to date")
    if status.release_url:
        lines.append(f"  Release URL     : {status.release_url}")
    if status.release_notes:
        lines.append("")
        lines.append("Release Notes:")
        for note_line in status.release_notes.splitlines():
            lines.append(f"  {note_line}")
    lines.extend(
        [
            "",
            "Upgrade commands:",
            f"  Git / editable : {status.upgrade_command_git}",
            f"  Docker Compose : {status.upgrade_command_docker}",
        ]
    )
    print("\n".join(lines))
    return 0


async def _serve_app(args: argparse.Namespace) -> int:
    from fish_harness.app import FishHarnessApp

    outbound_override: bool | None = None
    if args.live:
        outbound_override = True
    elif args.shadow:
        outbound_override = False

    overrides: dict[str, object] = {}
    if args.host:
        overrides["gui_host"] = args.host
    if args.port is not None:
        overrides["gui_port"] = int(args.port)

    cfg = HarnessConfig.load(
        config_path=args.config,
        outbound_enabled=outbound_override,
        **overrides,
    )
    app = FishHarnessApp(
        cfg,
        enable_onebot=not args.no_onebot,
        enable_sleep_time=not args.no_sleep_time,
    )

    stop_event = asyncio.Event()

    if os.environ.get("FISH_GUI_RESTART") == "systemd":
        def request_restart() -> None:
            if stop_event.is_set():
                return
            app.gui_app.state.restarting = True
            if app._uvicorn_server is not None:
                # Bound the drain time of long-lived SSE connections.
                app._uvicorn_server.config.timeout_graceful_shutdown = 5
            stop_event.set()

        app.gui_app.state.request_restart = request_restart

    loop = asyncio.get_running_loop()

    def _asyncio_exception_handler(
        _loop: asyncio.AbstractEventLoop,
        context: dict[str, Any],
    ) -> None:
        exc = context.get("exception")
        msg = context.get("message") or "Unhandled asyncio exception"
        logging.getLogger("fish_harness.cli").error(
            "Asyncio loop error: %s",
            msg,
            exc_info=exc if isinstance(exc, BaseException) else None,
        )

    loop.set_exception_handler(_asyncio_exception_handler)

    def _request_stop(*_sig: object) -> None:
        if not stop_event.is_set():
            logging.getLogger("fish_harness.cli").info("Shutdown signal received; stopping FishHarness cleanly...")
            stop_event.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, _request_stop)
        except (NotImplementedError, RuntimeError):
            try:
                signal.signal(sig, lambda _s, _f: loop.call_soon_threadsafe(_request_stop))
            except Exception:
                pass

    eff_conc = cfg.effective_max_concurrency
    logging.getLogger("fish_harness.cli").info(
        "FishHarness Web GUI listening on http://%s:%d (mode=%s, onebot=%s, concurrency=%s)",
        cfg.gui_host,
        cfg.gui_port,
        "live" if cfg.outbound_enabled else "shadow",
        not args.no_onebot,
        "unlimited" if eff_conc is None else eff_conc,
    )
    try:
        await app.serve_forever(stop_event=stop_event)
    finally:
        await app.stop()
    if getattr(app.gui_app.state, "restarting", False):
        return 75  # EX_TEMPFAIL triggers systemd Restart=on-failure.
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    _configure_environment()
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_logging(
        level_name=str(getattr(args, "log_level", "INFO")),
        verbose=bool(getattr(args, "verbose", False)),
        log_file=str(getattr(args, "log_file", "")),
    )

    if args.command == "init":
        return _cmd_init(args)
    if args.command == "migrate-maibot":
        return _cmd_migrate_maibot(args)
    if args.command == "replay":
        return _cmd_replay(args)
    if args.command == "diagnose":
        return _cmd_diagnose(args)
    if args.command == "check-update":
        return _cmd_check_update(args)
    if args.command == "run":
        try:
            return asyncio.run(_serve_app(args))
        except KeyboardInterrupt:
            return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
