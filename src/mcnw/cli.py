"""Command line: ``mcnw run|serve|drafts|doctor|kill|unkill|eval ...``."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time

from mcnw.config import SUBMIT_ACK, load_secrets, load_settings
from mcnw.ops.guards import KillSwitch, submission_permission
from mcnw.ops.logs import setup_logging


def _app(args: argparse.Namespace):  # type: ignore[no-untyped-def]
    from mcnw.app import build_app

    settings = load_settings(args.config)
    secrets = load_secrets()
    return build_app(
        settings, secrets, grok_mode=getattr(args, "grok", "live"), fixtures_dir=getattr(args, "fixtures", None)
    )


def cmd_run(args: argparse.Namespace) -> int:
    from mcnw.app import run_loop, run_once, serve_health

    app = _app(args)
    if args.loop:
        serve_health(app, args.host, args.port)
        run_loop(app)
        return 0
    print(json.dumps(run_once(app), indent=1, default=str))
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    from mcnw.app import serve_health

    app = _app(args)
    serve_health(app, args.host, args.port)
    while True:
        time.sleep(3600)


def cmd_drafts(args: argparse.Namespace) -> int:
    app = _app(args)
    since = time.time() - args.days * 86400
    for d in app.store.drafts(since):
        print(
            json.dumps(
                {
                    "post": f"https://x.com/i/status/{d['post_id']}",
                    "note": d["note_text"],
                    "verdict": (d["outcome"].get("verdict") or {}).get("contradiction"),
                    "confidence": (d["outcome"].get("verdict") or {}).get("confidence"),
                }
            )
        )
    print(
        json.dumps({"decisions": app.store.decision_counts(since), "spent_total_usd": app.store.spent_total()}),
        file=sys.stderr,
    )
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    from mcnw.media import ocr

    settings = load_settings(args.config)
    secrets = load_secrets()
    kill = KillSwitch(settings.writer.kill_switch_file)
    perm = submission_permission(settings, secrets, kill)
    report = {
        "config": settings.config_path,
        "submission_mode": settings.submission.mode.value,
        "submission_allowed": perm.allowed,
        "submission_reason": perm.reason,
        "kill_switch": kill.engaged(),
        "kill_switch_file": settings.writer.kill_switch_file,
        "state_dir": settings.writer.state_dir,
        "submit_ack_phrase": SUBMIT_ACK.get(settings.submission.mode),
        "xai_key": secrets.xai_api_key is not None,
        "x_credentials": secrets.has_x,
        "reverse_image": settings.reverse_image.provider,
        "ffmpeg": shutil.which("ffmpeg") is not None,
        "ffprobe": shutil.which("ffprobe") is not None,
        "tesseract": ocr.available(),
        "model": settings.grok.model,
        "daily_usd_cap": settings.budget.daily_usd_cap,
    }
    print(json.dumps(report, indent=1))
    return 0


def cmd_kill(args: argparse.Namespace) -> int:
    settings = load_settings(args.config)
    KillSwitch(settings.writer.kill_switch_file).engage(args.reason)
    print(f"kill switch engaged: {settings.writer.kill_switch_file}")
    return 0


def cmd_unkill(args: argparse.Namespace) -> int:
    settings = load_settings(args.config)
    KillSwitch(settings.writer.kill_switch_file).release()
    print(f"kill switch released: {settings.writer.kill_switch_file}")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    from mcnw.eval import components, replay

    if args.eval_cmd == "build":
        from mcnw.eval import dataset

        return dataset.main(args.rest)
    if args.eval_cmd == "record":
        return replay.record_main(args.rest)
    if args.eval_cmd == "replay":
        return replay.replay_main(args.rest)
    if args.eval_cmd == "components":
        return components.main(args.rest)
    if args.eval_cmd == "smoke":
        from mcnw.eval import smoke

        return smoke.smoke_main(args.rest)
    return 2


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="mcnw", description="Media Context Note Writer (dry-run by default)")
    p.add_argument("--config", default=None, help="TOML config (default: built-in defaults, dry_run)")
    p.add_argument("--log-level", default="INFO")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="process eligible posts once, or forever with --loop")
    r.add_argument("--loop", action="store_true")
    r.add_argument("--host", default="127.0.0.1")
    r.add_argument("--port", type=int, default=8080)
    r.add_argument("--grok", choices=["live", "record", "replay"], default="live")
    r.add_argument("--fixtures", default=None)
    r.set_defaults(func=cmd_run)

    s = sub.add_parser("serve", help="health and metrics endpoint only")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8080)
    s.set_defaults(func=cmd_serve)

    d = sub.add_parser("drafts", help="print drafted notes for review")
    d.add_argument("--days", type=float, default=7)
    d.set_defaults(func=cmd_drafts)

    sub.add_parser("doctor", help="show configuration and readiness").set_defaults(func=cmd_doctor)
    k = sub.add_parser("kill", help="engage the kill switch")
    k.add_argument("--reason", default="manual")
    k.set_defaults(func=cmd_kill)
    sub.add_parser("unkill", help="release the kill switch").set_defaults(func=cmd_unkill)

    e = sub.add_parser("eval", help="eval tools: build | record | replay | components | smoke")
    e.add_argument("eval_cmd", choices=["build", "record", "replay", "components", "smoke"])
    e.add_argument("rest", nargs=argparse.REMAINDER)
    e.set_defaults(func=cmd_eval)

    args = p.parse_args(argv)
    setup_logging(args.log_level)
    rc: int = args.func(args)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
