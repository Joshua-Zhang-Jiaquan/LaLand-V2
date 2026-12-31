"""Audit one endpoint or a pair from externally witnessed commitments."""

import argparse
import json
from . import audit, trajectory

if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    for name in ("private", "report", "expected", "receipt"):
        parser.add_argument("--" + name, nargs="+", required=True)
    parser.add_argument("--trajectory")
    parser.add_argument("--trajectory-sha256")
    a = parser.parse_args()
    records = list(zip(a.private, a.report, a.expected, a.receipt, strict=True))
    if len(records) == 1 and not a.trajectory and not a.trajectory_sha256:
        result = audit(*records[0])
    elif len(records) == 2:
        result = trajectory(*records, a.trajectory, a.trajectory_sha256)
    else:
        parser.error("provide one endpoint or two in chronological order")
    print(json.dumps(result, sort_keys=True, allow_nan=False, indent=2))
