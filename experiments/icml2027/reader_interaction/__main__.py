"""Recompute paired contrasts from the four authenticated development records."""

import argparse
import json
import os
from pathlib import Path


def run(root, step, windows, within):
    from boundary_snapshot.report import report
    from within_width.analysis import _public, _read
    from .checks import sources, validate, check
    from .metrics import compare

    identity, _, _ = sources(step, windows, within)
    width = identity["cap"]
    receipts = report()
    public, pins = _public(step, width, receipts)
    check(dict(**pins, within_width=within) == identity["sources"])
    packets = _read(root, step, width, receipts, public)
    result = dict(**identity, results=compare(packets))
    validate(result, step, windows, within)
    return result


def main():
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[name] = "1"
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--step", type=int, required=True, choices=(10882, 11394, 11650, 11778))
    p.add_argument("--windows", required=True)
    p.add_argument("--within", required=True)
    print(json.dumps(run(**vars(p.parse_args())), sort_keys=True, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
