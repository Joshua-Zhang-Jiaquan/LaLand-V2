import argparse, json
from pathlib import Path
from . import summary

p = argparse.ArgumentParser(allow_abbrev=False)
p.add_argument("--private", type=Path, required=True)
print(
    json.dumps(
        summary(p.parse_args().private), sort_keys=True, indent=2, allow_nan=False
    )
)
