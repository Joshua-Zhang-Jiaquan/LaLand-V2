"""Private workload preparation, supervised eight-rank execution and independent replay."""

import argparse
import json
import os
from pathlib import Path

from . import contract, evidence, run


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("prepare", "run", "verify"):
        p = commands.add_parser(name, allow_abbrev=False)
        p.add_argument("--out", type=Path, required=True)
        if name != "verify":
            p.add_argument("--data", type=Path, required=True)
            p.add_argument("--checkpoint", type=Path, nargs="+", action="extend", required=True)
        if name == "prepare":
            p.add_argument("--workload", required=True)
            p.add_argument("--sha256", nargs="+", action="extend", required=True)
        else:
            p.add_argument("--plan", type=Path, required=True)
            p.add_argument("--expected", required=True)
        if name == "verify":
            p.add_argument("--receipt", required=True)
    args = parser.parse_args(argv)
    os.umask(0o077)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if args.action == "prepare":
        pin = contract.prepare(args.checkpoint, args.sha256, args.data, args.workload, args.out)
        print(json.dumps(dict(plan_sha256=pin, arguments=len(args.checkpoint))), flush=True)
    elif args.action == "run":
        receipt = run.run(
            root=args.data,
            paths=args.checkpoint,
            plan_path=args.plan,
            expected=args.expected,
            out=args.out,
        )
        if receipt:
            print(json.dumps(dict(complete_sha256=receipt)), flush=True)
    else:
        verified = evidence.verify(
            args.plan, expected=args.expected, out=args.out, receipt=args.receipt
        )
        print(
            json.dumps(
                dict(
                    verified=True,
                    arms=len(verified["arms"]),
                    measurements=len(verified["index"]["entries"]),
                    complete_sha256=args.receipt,
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
