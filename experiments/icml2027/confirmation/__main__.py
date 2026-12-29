"""Check an already authorized private JSON packet on stdin. No case or model discovery."""

import argparse
import json
import os
from pathlib import Path
import sys

from data import check
from .review import review


def decode(raw):
    def unique(pairs):
        check(len(dict(pairs)) == len(pairs), "duplicate evidence field")
        return dict(pairs)

    def reject(_):
        raise ValueError("invalid number")

    packet = json.loads(raw, object_pairs_hook=unique, parse_constant=reject)
    check(
        isinstance(packet, dict)
        and packet.keys()
        <= {"comparisons", "lock", "inventory", "histories", "timings", "previous", "nominees"},
        "private packet contains unexpected fields",
    )
    return packet


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--registered", required=True, help="pre-case intent commitment")
    p.add_argument("--expected", required=True, help="independent panel lock commitment")
    p.add_argument("--evidence", required=True, help="post-measurement auditor commitment")
    p.add_argument("--out", required=True, type=Path, help="new private result path")
    args = p.parse_args()
    os.umask(0o077)
    packet = decode(sys.stdin.buffer.read())
    result = review(
        **packet,
        registered=args.registered,
        expected=args.expected,
        expected_evidence=args.evidence,
    )
    raw = json.dumps(result, sort_keys=True, allow_nan=False, indent=2) + "\n"
    with args.out.open("x", encoding="utf-8") as f:
        f.write(raw)
    check(args.out.read_text(encoding="utf-8") == raw, "failed private readback")
    print(
        json.dumps(
            {
                "stage": result["stage"],
                "review_required": True,
                "serving_pending": result["serving"]["pending"],
            }
        )
    )


if __name__ == "__main__":
    main()
