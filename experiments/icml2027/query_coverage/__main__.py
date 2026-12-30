"""Print one public coverage aggregate after all route checks pass."""

from argparse import ArgumentParser
from pathlib import Path
import sys
from query_replay.binding import SLOTS

from .diagnostic import run, _encode


def main():
    cli = ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--slot", required=True, type=int, choices=tuple(SLOTS))
    cli.add_argument(
        "--sha256", required=True, help="Independently pinned public screen report SHA-256"
    )
    cli.add_argument("--checkpoint", required=True, type=Path)
    cli.add_argument("--data", required=True, type=Path)
    cli.add_argument("--replay", type=Path)
    cli.add_argument("--replay-sha256")
    args = cli.parse_args()
    if (args.replay is None) != (args.replay_sha256 is None):
        cli.error("Provide both --replay and --replay-sha256")
    result = run(
        args.slot,
        args.sha256,
        args.checkpoint,
        args.data,
        prior=args.replay,
        prior_sha256=args.replay_sha256,
    )
    sys.stdout.buffer.write(_encode(result))


if __name__ == "__main__":
    main()
