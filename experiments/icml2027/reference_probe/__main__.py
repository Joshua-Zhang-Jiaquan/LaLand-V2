"""Probe one pinned snapshot using only deterministic synthetic inputs."""

import argparse
import os
from pathlib import Path

from iterative.comparison import digest
from reference_audit.snapshot import compact

from .protocol import MODELS, TIERS, loader, run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--loader", action="store_true", help="print the loader digest and exit")
    p.add_argument("--model", choices=MODELS, default=MODELS[0])
    p.add_argument("--folder", type=Path)
    p.add_argument("--cap", type=int, choices=TIERS)
    p.add_argument("--positions", type=int, help="smaller diagnostic only")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.loader:
        print(digest(loader()))
        return 0
    if args.folder is None or args.cap is None or args.out is None:
        p.error("need --folder, --cap, --out")
    n = args.cap if args.positions is None else args.positions
    if not 4096 <= n <= args.cap:
        p.error("--positions must be between 4096 and the chosen cap")
    if args.out.resolve().is_relative_to(args.folder.resolve()):
        p.error("keep output outside the immutable snapshot")
    with os.fdopen(os.open(args.out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as f:
        row = run(args.folder, args.model, args.cap, n)
        f.write(compact(row))
        f.flush()
        os.fsync(f.fileno())
    print(row["status"], digest(row))
    return 0 if row["status"] in {"complete", "partial"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
