"""Read-only development replay. Supply the independently recorded ticket and parent pins."""

import argparse
import json
from pathlib import Path

from data import read

from .gates import STOPS, audit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--ticket", required=True, type=Path)
    p.add_argument("--expected", required=True)
    p.add_argument("--parent")
    p.add_argument("--through", required=True, type=int, choices=STOPS)
    a = p.parse_args()
    result = audit(a.out, a.through, ticket=read(a.ticket), expected=a.expected, parent=a.parent)
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    if result["passed"] is False:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
