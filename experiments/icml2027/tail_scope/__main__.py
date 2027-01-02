"""Recheck the frozen roster and verify metadata and file status only."""
from argparse import ArgumentParser
import json
from pathlib import Path

from . import audit

if __name__ == "__main__":
    p = ArgumentParser(allow_abbrev=False)
    p.add_argument("--pilot",type=Path,required=True)
    report,_,_ = audit(p.parse_args().pilot)
    print(json.dumps(report,sort_keys=True,allow_nan=False,indent=2))
