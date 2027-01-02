"""All-or-nothing, local qualification. Emit only an aggregate receipt."""
import argparse
from pathlib import Path
import json
import os
import sys

from restart_audit import check, digest, file_hash, read
from . import HERE, valid
from .guard import AUDIT, PLAN, Guard, pin

BOUND = "370dbe122bff1bbe7cdf2fb02f853109d87a39f243f6564d6e14023c1a0522e9"
FILTER = "bb1424e932142e652286f603d8d0afeb372e2d2c335b0ce130f67635f6d44aba"
VERSION = "tail-reader-clearance-v1"


def source():
    pin()
    files = {"guard":HERE/"guard.py","screen":HERE.parent/"tail_filter/__init__.py",
             "binding":Path(__file__).resolve()}
    system = {k:file_hash(path) for k,path in files.items()}
    check(system["guard"] == BOUND and system["screen"] == FILTER, "source guard changed")
    return digest(system)


def verify(row):
    check(type(row) is dict and set(row) == {"version","sources","audit","inputs","screen",
                                               "plan","passed","training"}
          and row["version"] == VERSION and row["sources"] == source() and row["audit"] == AUDIT
          and row["plan"] == PLAN and row["passed"] is True and row["training"] is False
          and valid(row["inputs"]) and valid(row["screen"]) and row["screen"] != row["inputs"],
          "incomplete source qualification")
    return row


def qualify(pilot):
    origins = source()
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and os.environ.get("TOKENIZERS_PARALLELISM")
          == "false" and "torch" not in sys.modules, "isolated CPU qualification required")
    import tail_filter
    check(Path(tail_filter.__file__).resolve() == HERE.parent/"tail_filter/__init__.py",
          "unexpected training filter")
    guard = Guard(pilot)
    result = tail_filter.verify(pilot, AUDIT, guard.load)
    check(type(result) is dict and set(result) == {"passed","commitment","version"}
          and result["version"] == "tail-filter-v1" and valid(result["commitment"]),
          "training filter or source custody failed")
    if result["passed"] is not True:
        return dict(version=VERSION, sources=origins, audit=AUDIT, inputs=None,
                    screen=result["commitment"], plan=PLAN, passed=False, training=False)
    return verify(dict(version=VERSION, sources=origins, audit=AUDIT, inputs=guard.bind(),
                       screen=result["commitment"], plan=PLAN, passed=True, training=False))


def require_approval(pin_value):
    check(valid(pin_value), "missing source receipt")
    return verify(read(HERE/"qualification.json",pin_value))


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--pilot",type=Path,required=True)
    args = p.parse_args()
    os.umask(0o077)
    try:
        result = qualify(args.pilot)
    except Exception:
        sys.exit("Training-source qualification did not complete.")
    print(json.dumps(result,sort_keys=True,indent=2,allow_nan=False))
