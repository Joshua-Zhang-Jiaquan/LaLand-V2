import argparse
import json
from pathlib import Path
from . import collect

if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--root", type=Path, required=True)
    print(
        json.dumps(
            collect(p.parse_args().root), sort_keys=True, indent=2, allow_nan=False
        )
    )
