"""Reuse the established generated FP64 reference, without changing any fixture or input."""

from hashlib import sha256
import json
import os
from pathlib import Path

import torch
from architecture import memory
from confirmation_training.binding import bind
from positive_online import audit as original
from positive_scan import audit as prior
from positive_tile import TiledPrefix, stress

from .reader import Adaptive


class _Last:
    """Bridge the one-query audit to a full native cut, reading the last boundary only."""

    def __init__(self):
        self.reader = Adaptive()

    def scan(self, per, f, w):
        self.f, self.w = f, w
        return memory.scan(per, f, w)

    def partition(self, last, pos, sel, keys, values, mode):
        k, v = keys.dense(), values.dense()
        if mode != "surviving" or pos.tolist() != [k.size(1) - 2]:
            raise ValueError("unexpected exposure")
        ids = sel.new_full((1, k.size(1) // 2, 2), -1)
        ids[:, -1:] = sel
        row = self.reader.step(k, v, ids, forget=self.f, write=self.w)
        if self.reader.repairs > 1:
            raise ValueError("alarm on a prefix with no selected older pages")
        return tuple(x[:, -1:] for x in row)


def signed():
    """A large promoted value can defeat the heuristic even when all keys are uniform."""
    k = torch.zeros(1, 8, 1, 16, 2)
    v = torch.ones_like(k)
    v[:, 0] = 2**26
    ids = torch.full((1, 4, 2), -1)
    ids[:, -1] = torch.tensor([0, 4])
    reader = Adaptive()
    answer = reader.step(k, v, ids)[0][0, -1, 0, 0]
    tree = TiledPrefix(mode="batch").append(k, v)
    direct = tree.read(torch.tensor([6]), ids[:, -1:]).state[0, 0, 0, 0]
    # At width two, each of the 3 retained pages contributes 16 * 0.5 in each column.
    return dict(
        exact=24,
        alarm=bool(reader.repairs),
        mass=float(answer[-1]),
        adaptive=float(answer[0]),
        batch=float(direct[0]),
    )


def audit():
    if (
        not __debug__
        or torch.get_num_threads() != 1
        or os.environ.get("CUDA_VISIBLE_DEVICES") != ""
    ):
        raise ValueError("CPU only, single threaded, with assertions enabled")
    raw = Path(original.__file__).with_name("numerical.json").read_bytes()
    if sha256(raw).hexdigest() != stress.INPUT:
        raise ValueError("changed reference cases")
    inputs = json.loads(raw)
    batch = stress.run("batch")
    results = []
    for row in inputs["cases"]:
        key = {k: row[k] for k in ("case", "policy", "seeds")}
        native_batch, adaptive, repaired = [], [], []
        for seed in key["seeds"]:
            spec = (key["case"], key["policy"], seed)
            truth = prior._run(*spec, "fp64")
            adapter = _Last()
            trial = bind(prior._run, memory=adapter)(*spec, "native")
            native = prior._run(*spec, "native")
            positive = batch(*spec)
            repaired.append(bool(adapter.reader.repairs))
            native_batch.append(
                dict(native=prior._compare(native, truth), tree=prior._compare(positive, truth))
            )
            stats = prior._compare(trial, truth)
            adaptive.append(dict(native=stats, tree=stats))
        ref = prior._reduce(native_batch)
        if ref["native"] != row["native"]:
            raise ValueError("native reference drift")
        results.append(
            dict(
                **key,
                alarms=repaired,
                native=ref["native"],
                batch=ref["tree"],
                adaptive=prior._reduce(adaptive)["tree"],
            )
        )
    if sum(len(x["seeds"]) for x in results) != 47:
        raise ValueError("wrong cohort")
    return dict(
        source=stress.INPUT,
        device="cpu",
        torch=str(torch.__version__),
        threshold=1 / 16,
        cases=results,
        counterexample=signed(),
        hardware_qualified=False,
    )


if __name__ == "__main__":
    print(json.dumps(audit(), allow_nan=False, sort_keys=True, indent=2))
