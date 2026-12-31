"""Replay approved CPU analysis modules only."""

import sys
from . import launch, MODULES

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in MODULES:
        raise SystemExit(
            "Supply one historical analysis module from " + ", ".join(sorted(MODULES))
        )
    launch(["-m", *sys.argv[1:]])
