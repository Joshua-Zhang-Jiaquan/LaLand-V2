import argparse
import json
from pathlib import Path
import torch
from .protocol import collect

if __name__ == "__main__":
    cli = argparse.ArgumentParser(allow_abbrev=False)
    for field in ("root", "pilot", "private", "failed-private"):
        cli.add_argument("--" + field, type=Path, required=True)
    cli.add_argument("--receipt")
    cli.add_argument("--replay", action="store_true")
    torch.set_num_threads(1)
    result, _ = collect(**vars(cli.parse_args()))
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
