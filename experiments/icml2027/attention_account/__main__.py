"""Build and verify a case-free dense versus sliding-window execution summary."""

from argparse import ArgumentParser
from pathlib import Path
from .account import build, sha, verify


def main():
    cli = ArgumentParser(description=__doc__, allow_abbrev=False)
    modes = cli.add_subparsers(dest="mode", required=True)
    for mode in ("build", "verify"):
        p = modes.add_parser(mode, allow_abbrev=False)
        p.add_argument("--reports", type=Path, required=True)
        for name in ("dense", "window"):
            p.add_argument("--" + name, type=Path, required=mode == "build")
        if mode == "build":
            p.add_argument("--out", type=Path, required=True)
        else:
            p.add_argument("--result", type=Path, required=True)
            p.add_argument("--sha256", required=True)
    a = cli.parse_args()
    try:
        if a.mode == "build":
            raw = build(a.reports, a.dense, a.window)
            with a.out.open("xb") as f:
                f.write(raw)
            pin = verify(a.out.read_bytes(), a.reports, sha256=sha(raw))
        else:
            pin = verify(
                a.result.read_bytes(), a.reports, sha256=a.sha256, dense=a.dense, window=a.window
            )
    except (OSError, ValueError, TypeError, AttributeError, KeyError, IndexError, ArithmeticError):
        cli.exit(1, "Unable to reconcile the two control receipts.\n")
    print(pin)


if __name__ == "__main__":
    main()
