"""Emit case-free aggregate measurements. This command does not contact the scheduler."""

import argparse
import json
from pathlib import Path

from .cost import CAPS
from .measure import report

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("root", type=Path)
p.add_argument("--through", type=int, required=True)
p.add_argument("--available", type=float, nargs=3, metavar=("SCREEN", "FINALIST", "RESERVE"))
p.add_argument("--billed-ratio", type=float, default=1.0)
a = p.parse_args()
remaining = dict(zip(CAPS, a.available, strict=True)) if a.available is not None else None
result = report(a.root, a.through, available=remaining, billed_ratio=a.billed_ratio)
print(json.dumps(result, allow_nan=False, indent=2, sort_keys=True))
