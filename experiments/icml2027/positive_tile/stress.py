"""Replay the public stress cohort with the candidate injected only into a private CPU fixture."""

from functools import partial
from hashlib import sha256
import json
import os
from pathlib import Path
from types import FunctionType

import torch
from positive_online import audit as original
from positive_scan import audit as prior
from .reader import TiledPrefix

INPUT = "8e27ff933ae6c13e9044e07c13956707089bfc8318dbf855528288e773d5279d"


def run(mode):
    if mode not in ("batch", "factor"):
        raise ValueError("unrecognized read")
    fn = original.online
    if fn.__closure__ or "Prefix" not in fn.__code__.co_names:
        raise ValueError("different fixture")
    return FunctionType(fn.__code__, {**vars(original), "Prefix": partial(TiledPrefix, mode=mode)})


def stress():
    if (
        not __debug__
        or torch.get_num_threads() != 1
        or os.environ.get("CUDA_VISIBLE_DEVICES") != ""
    ):
        raise ValueError("CPU only, single threaded, with assertions enabled")
    raw = Path(original.__file__).with_name("numerical.json").read_bytes()
    if sha256(raw).hexdigest() != INPUT:
        raise ValueError("changed reference")
    inputs = json.loads(raw)
    results = []
    modes = {name: run(name) for name in ("batch", "factor")}
    for row in inputs["cases"]:
        key = {k: row[k] for k in ("case", "policy", "seeds")}
        cohort = {m: [] for m in ("online", *modes)}
        for seed in key["seeds"]:
            spec = (key["case"], key["policy"], seed)
            truth = prior._run(*spec, "fp64")
            for name, runner in {"online": original.online, **modes}.items():
                stats = prior._compare(runner(*spec), truth)
                cohort[name].append(dict(native=stats, tree=stats))
        stats = {m: prior._reduce(data)["tree"] for m, data in cohort.items()}
        if stats.pop("online") != row["online"]:
            raise ValueError("original reference result changed")
        results.append({**key, **stats})
    if sum(len(x["seeds"]) for x in results) != 47:
        raise ValueError("wrong cohort")
    return dict(
        source=INPUT,
        device="cpu",
        torch=str(torch.__version__),
        cases=results,
        single_query=True,
        hardware_qualified=False,
    )


if __name__ == "__main__":
    print(json.dumps(stress(), allow_nan=False, sort_keys=True, indent=2))
