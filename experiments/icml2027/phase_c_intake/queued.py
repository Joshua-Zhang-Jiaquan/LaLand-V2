"""Additional read-only checks composed with the original isolated launcher."""

import json
import os
from pathlib import Path
import sys


def verify_preserved(base, op, ns):
    require, sha = ns["require"], ns["sha"]
    pins = op["preserved"]
    require(type(pins) is dict and pins, "no prior reporting inputs")
    for relative, pin in pins.items():
        path = base / relative
        require(
            path.is_relative_to(base)
            and str(path.relative_to(base)) == relative
            and path.resolve(strict=True) == path
            and sha(path) == pin,
            "changed prior reporting input",
        )

    # A clean pause can occur after the first common-price checkpoint. The
    # original launcher hashes the latest payload. Verify the earlier winner too.
    chosen = op["match"]["published"]
    if chosen is not None and chosen["step"] != op["step"]:
        step = chosen["step"]
        path = base / "results" / op["name"] / f"step-{step:06d}.pt"
        meta = ns["read"](path.with_suffix(".json"), op["retained"][str(step)])
        require(sha(path) == meta["sha256"], "changed matched payload")


def start_verified(raw, args, ns):
    try:
        argv = ns["check"](raw, args)
        base = Path(args[1])
        approved = json.loads(raw)["phase_c"]["operation"]
        op = ns["read"](base / "locks/phase-c" / (approved + ".json"), approved)
        verify_preserved(base, op, ns)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError):
        sys.exit("phase C launch refused: missing or malformed evidence")
    os.execvp(argv[0], argv)
