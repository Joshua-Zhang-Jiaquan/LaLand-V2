import argparse
from pathlib import Path
import json

from . import run

p = argparse.ArgumentParser(allow_abbrev=False)
for k in ("first", "second", "report"):
    p.add_argument("--" + k, type=Path, required=True)
p.add_argument("--expected", required=True)
print(
    json.dumps(run(**vars(p.parse_args())), sort_keys=True, allow_nan=False, indent=2)
)
