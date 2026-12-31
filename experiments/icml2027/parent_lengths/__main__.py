import argparse
import json
from pathlib import Path
from . import run

if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--pilot", type=Path, required=True)
    print(
        json.dumps(run(p.parse_args().pilot), sort_keys=True, indent=2, allow_nan=False)
    )
