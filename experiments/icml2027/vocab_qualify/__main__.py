"""Synthetic CE only. This command has no scheduling or data arguments."""

import argparse
import json
import os
from pathlib import Path
import threading
import time
from . import protocol as p


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    subs = cli.add_subparsers(dest="command", required=True)
    for verb in ("run", "verify", "cpu"):
        sub = subs.add_parser(verb, allow_abbrev=False)
        sub.add_argument("--mode", required=True, choices=p.MODES if verb != "cpu" else p.MODES[:2])
        if verb != "cpu":
            sub.add_argument("--release-sha256", required=True)
            sub.add_argument("--out", required=True, type=Path)
        if verb == "verify":
            sub.add_argument("--expected", required=True)
    args = cli.parse_args(argv)
    if args.command == "verify":
        from .verify import replay

        result = replay(
            args.out, expected=args.expected, release_sha256=args.release_sha256, mode=args.mode
        )
        print(json.dumps(result, sort_keys=True, allow_nan=False))
        return 0 if result["passed"] else 2
    if args.command == "cpu":
        from .trial import cpu_smoke

        print(json.dumps(cpu_smoke(args.mode), sort_keys=True, allow_nan=False))
        return 0
    start = time.monotonic_ns()
    watchdog = threading.Timer(p.CAP - 10, os._exit, args=(124,))
    watchdog.daemon = True
    watchdog.start()
    os.umask(0o077)
    try:
        ledger = p.ROOT / "files.sha256"
        p.check(
            ledger.is_file()
            and ledger.resolve() == ledger
            and ledger.stat().st_size < 2**20
            and os.environ.get("TRITON_INTERPRET", "0") == "0",
            "approved worker archive required",
        )
        manifest = ledger.read_bytes().decode("ascii")
        source = p.source(args.mode, args.release_sha256, manifest, worker=True)
        p.check_imports()
        from .runner import run

        p.check_imports()
        passed = run(args.out, args.mode, source, manifest, start)
        return 0 if passed else 2
    finally:
        watchdog.cancel()


if __name__ == "__main__":
    raise SystemExit(main())
