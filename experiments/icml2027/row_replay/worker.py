"""One offline setting per process. Never loads a checkpoint, corpus or persisted input."""

from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
from pathlib import Path
import json
import os
import platform
import sys

import numpy as np
import torch

from data import check
from stream_update.state import fingerprint
from .compare import metrics
from .study import CELLS, run

MODE = "row-replay-cpu-v1"
DESIGN = "a3d6c26457759ff514b9453e1fcd69244232160ac835143c7ac8d0c1b0bb7faf"
HERE = Path(__file__).resolve().parent
GRID = tuple(product(("diffusion", "ar"), ("fp32", "bf16"), (4, 2)))


def encode(value):
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def digest(data):
    return sha256(data).hexdigest()


def identity():
    root = HERE.parents[2]
    files = {}
    for name, mod in tuple(sys.modules.items()):
        path = getattr(mod, "__file__", None)
        # Frameworks can assign generated functions a virtual relative filename.
        if type(path) is not str or not path.endswith(".py") or not Path(path).is_absolute():
            continue
        p = Path(path).resolve()
        if p.is_relative_to(root):
            files[str(p.relative_to(root))] = digest(p.read_bytes())
    check(digest((HERE / "DESIGN.md").read_bytes()) == DESIGN, "unregistered design")
    check(
        all(
            "experiments/icml2027/" + n in files
            for n in (
                "architecture/network.py",
                "training/objective.py",
                "row_replay/study.py",
                "row_replay/compare.py",
                "row_replay/worker.py",
            )
        ),
        "unexpected source location",
    )
    return dict(
        version=MODE,
        design=DESIGN,
        files=len(files),
        code=digest(encode(files)),
        torch=str(torch.__version__),
        numpy=str(np.__version__),
        python=platform.python_version(),
        hardware_eligible=False,
    )


def compare(ref, trial):
    check(
        trial.inputs == ref.inputs and trial.initial == ref.initial and len(trial.inputs) == 16,
        "changed initial state or effective inputs",
    )
    check(
        trial.tensors.keys() == ref.tensors.keys() and trial.route.shape == ref.route.shape,
        "changed metrics or routes",
    )
    diffs = {name: metrics(ref.tensors[name], data) for name, data in trial.tensors.items()}
    changed = (ref.route != trial.route).any(-1).sum().item()
    identical = (
        changed == 0
        and all(m["exact"] for m in diffs.values())
        and encode([ref.norm, ref.stats]) == encode([trial.norm, trial.stats])
    )
    return dict(
        identical=identical,
        changed_pairs=changed,
        step=trial.stats,
        gradient_norm=trial.norm,
        work=trial.work,
        comparisons=diffs,
    )


def measure(decoder, precision, group):
    check((decoder, precision, group) in GRID, "unknown setting")
    options = (decoder, precision == "bf16", group)
    ref = run(CELLS[0], *options)
    # A second, independently initialized serial update checks bit reproducibility.
    baseline = compare(ref, run(CELLS[0], *options))
    check(baseline["identical"] and baseline["work"] == ref.work, "failed serial repeat")
    cells = {CELLS[0]: baseline}
    for cell in CELLS[1:]:
        cells[cell] = compare(ref, run(cell, *options))
    return dict(
        decoder=decoder,
        precision=precision,
        group=group,
        inputs_sha256=digest(encode(ref.inputs)),
        initial=ref.initial,
        reference_pages=fingerprint({"pairs": ref.route}),
        cells=cells,
    )


def main():
    cli = ArgumentParser(allow_abbrev=False)
    cli.add_argument("--identity", action="store_true")
    cli.add_argument("--setting", type=int, choices=range(len(GRID)))
    cli.add_argument("--expected")
    args = cli.parse_args()
    check(
        os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        and all(
            os.environ.get(k) == "1"
            for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
        )
        and torch.get_num_threads() == 1
        and not torch.cuda.is_initialized()
        and torch.get_default_device().type == "cpu"
        and __debug__,
        "expected offline CPU rehearsal",
    )
    source = identity()
    if args.identity:
        check(args.expected is args.setting is None, "identity only")
        print(digest(encode(source)))
        return
    check(args.setting is not None and args.expected == digest(encode(source)), "source mismatch")
    result = measure(*GRID[args.setting])
    check(identity() == source, "worker source changed")
    sys.stdout.buffer.write(encode(dict(source=source, setting=args.setting, result=result)))


if __name__ == "__main__":
    main()
