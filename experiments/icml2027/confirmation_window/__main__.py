"""Read one projected scenario from standard input and write an offline report."""

import json
import sys

from . import project


def _unique(pairs):
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError("Duplicate field")
    return value


def main():
    try:
        request = json.load(sys.stdin, object_pairs_hook=_unique)
        result = project(**request)
    except (TypeError, ValueError, RecursionError):
        print("Invalid confirmation timing scenario", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False))
    point = result["target"]
    return int(not (point["passes_necessary_checks"] if point else result["necessary_windows"]))


if __name__ == "__main__":
    sys.exit(main())
