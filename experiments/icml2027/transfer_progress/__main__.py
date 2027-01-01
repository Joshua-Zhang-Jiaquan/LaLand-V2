"""Write durable private observations every 24 quartets and print the original final pin."""

from argparse import ArgumentParser
from pathlib import Path
import sys

from . import capture


def main():
    cli = ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--sha256", required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--progress", type=Path, required=True)
    cli.add_argument("--resume", metavar="LAST_RECEIPT_SHA256")
    a = cli.parse_args()

    from frozen_transfer import capture as base

    base.torch.set_num_threads(1)
    base.torch.set_num_interop_threads(1)
    pin = capture(a.source, a.sha256, a.out, lambda line: print(line, file=sys.stderr, flush=True),
                  progress=a.progress, resume=a.resume)
    print(pin, flush=True)


if __name__ == "__main__":
    main()
