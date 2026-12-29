"""Only emit aggregate values, never print input paths, digests or file contents."""

import argparse
import json
from .check import audit_pair


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", required=True)
    parser.add_argument("--pointer", required=True)
    args = parser.parse_args()
    try:
        result = audit_pair(args.evidence, args.pointer)
        output = json.dumps(result, allow_nan=False, sort_keys=True, indent=2)
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        ArithmeticError,
        AttributeError,
    ):
        parser.exit(
            1,
            "Profile audit failed. Check the receipt format and the paired screen definitions.\n",
        )
    print(output)


if __name__ == "__main__":
    main()
