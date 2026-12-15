"""Command-line interface for FishHarness (`fish-harness`)."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import signal
import sys
from pathlib import Path
from typing import Sequence

from fish_harness.config import HarnessConfig


def _configure_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fish-harness",
        description="FishHarness — single-brain QQ / OneBot v11 AI agent harness",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging")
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
    loop = asyncio.get_running_loop()

    def _request_stop(*_sig: object) -> None:
        stop_event.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, _request_stop)
        except (NotImplementedError, RuntimeError):
            try:
                signal.signal(sig, lambda _s, _f: loop.call_soon_threadsafe(stop_event.set))
            except Exception:
                pass

    logging.getLogger("fish_harness.cli").info(
        "FishHarness Web GUI listening on http://%s:%d (mode=%s, onebot=%s)",
        cfg.gui_host,
        cfg.gui_port,
        "live" if cfg.outbound_enabled else "shadow",
        not args.no_onebot,
    )
    try:
        await app.serve_forever(stop_event=stop_event)
    finally:
        await app.stop()
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_logging(verbose=bool(getattr(args, "verbose", False)))

    if args.command == "init":
        return _cmd_init(args)
    if args.command == "migrate-maibot":
        return _cmd_migrate_maibot(args)
    if args.command == "replay":
        return _cmd_replay(args)
    if args.command == "run":
        try:
            return asyncio.run(_serve_app(args))
        except KeyboardInterrupt:
            return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
