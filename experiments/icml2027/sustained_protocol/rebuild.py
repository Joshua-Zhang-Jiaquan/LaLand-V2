"""Rebuild the fixed generated 131K input commitments. This reads no language data."""

import json
from generated_step.rows import Generated


def sequence():
    return [Generated(index).digest() for index in range(10883, 11003)]


if __name__ == "__main__":
    print(json.dumps(sequence(), indent=2))
