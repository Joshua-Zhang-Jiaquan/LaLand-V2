"""Single-process CPU measurements on generated models with one registered schedule."""

from argparse import ArgumentParser
from itertools import product
from pathlib import Path
import os
import sys

import torch
from data import check
from row_replay import worker as reference

from . import frontier, meta, numerical
from .policy import SCHEDULES

DESIGN = "1fd821bdc7e510e928b113c9a33e9fe94f992577236746f2f8d47c8b94d918e4"
HERE = Path(__file__).resolve().parent
NUMERICAL = tuple(product(("diffusion", "ar"), (4, 2)))
METADATA = tuple(product(("diffusion", "ar"), SCHEDULES))


def identity():
    check(
        __debug__
        and torch.get_num_threads() == 1
        and torch.get_default_device().type == "cpu"
        and not torch.cuda.is_initialized()
        and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        and all(
            os.environ.get(s) == "1"
            for s in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
        )
        and reference.digest((HERE / "DESIGN.md").read_bytes()) == DESIGN
        and len(METADATA) == 16
        and getattr(frontier, "compare", None) is not None,
        "incorrect CPU scope",
    )
    return dict(
        version="selective-replay-cpu-v1",
        design=DESIGN,
        backend=reference.identity(),
        generated=True,
        hardware_qualified=False,
        apply_to_trainer=False,
    )


def main():
    parser = ArgumentParser(allow_abbrev=False)
    parser.add_argument("--identity", action="store_true")
    parser.add_argument("--expected")
    parser.add_argument("--setting", type=int, choices=range(20))
    a = parser.parse_args()
    source = identity()
    pin = reference.digest(reference.encode(source))
    if a.identity:
        check(a.expected is None and a.setting is None, "identity only")
        print(pin)
        return
    check(a.expected == pin and a.setting is not None, "incorrect run identity")
    if a.setting < len(NUMERICAL):
        kind = "tiny"
        result = numerical.sample(*NUMERICAL[a.setting])
    else:
        kind = "metadata"
        result = meta.sample(*METADATA[a.setting - len(NUMERICAL)])
    check(source == identity(), "implementation changed")
    sys.stdout.buffer.write(
        reference.encode(dict(source=source, setting=a.setting, kind=kind, result=result))
    )


if __name__ == "__main__":
    main()
