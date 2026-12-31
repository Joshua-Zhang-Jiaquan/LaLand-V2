"""Greedy readout parity and tensor creation audit on registered training samples only."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from pointer_posterior import qualify
from donor_65.members import require, sha
from . import from_terms

HERE = Path(__file__).resolve().parent


class Footprint(TorchDispatchMode):
    """Count new output tensors of ATen operations, excluding aliases of their inputs."""

    def __init__(self, shape):
        super().__init__()
        self.shape = tuple(shape)
        self.maximum = 0
        self.dense = 0
        self.bytes = 0
        self.calls = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        touched = set()
        for x in torch.utils._pytree.tree_leaves((args, kwargs)):
            if isinstance(x, torch.Tensor) and x.numel():
                touched.add(x.untyped_storage().data_ptr())
        out = func(*args, **kwargs)
        self.calls += 1
        for x in torch.utils._pytree.tree_leaves(out):
            if not isinstance(x, torch.Tensor) or not x.numel():
                continue
            key = x.untyped_storage().data_ptr()
            if key not in touched:
                touched.add(key)
                self.maximum = max(self.maximum, x.numel())
                self.bytes += x.untyped_storage().nbytes()
                self.dense += int(tuple(x.shape) == self.shape)
        return out

    def result(self):
        return dict(
            largest_new_tensor_elements=self.maximum,
            cumulative_new_output_bytes=self.bytes,
            vocabulary_matrix_outputs=self.dense,
            dispatches=self.calls,
        )


def verify(net, x):
    require(
        not net.training
        and net.cfg.decoder == "ar"
        and net.cfg.alignment
        and net.cfg.retrieval == "lexical",
        "wrong architecture",
    )
    labels = x[:, -256:].reshape(1, 8, 32)
    prefix = net.commit(x[:, :-256])
    rot = net.rotation(labels, x.shape[1] - 256)
    plan, bank, *_ = net.prepare(labels, rot, False, False, prefix)
    h, _, mass = net.denoise(labels, labels.new_ones(labels.shape[:2]), rot, plan, bank)
    require(torch.isfinite(mass).all() and torch.isfinite(h).all(), "nonfinite reader")
    read = bank[5]
    head = net.copy_head
    slots = torch.arange(256).reshape_as(labels)
    counts = {}
    match, error, total, ties, smallest = 0, 0.0, 0, 0, float("inf")
    for i in range(4):
        mask = (slots // 64) == i
        raw = net.logits(h[mask])
        require(raw.size(0) == 64 and raw.size(1) > 65536, "unexpected projection")
        with Footprint(raw.shape) as previous:
            reference = head.combine(raw, h, read, mask)
            score, ids = reference.max(-1)
        gap = reference.topk(2, dim=1).values
        gap = gap[:, 0] - gap[:, 1]
        ties += int((gap <= 4e-5).sum())
        smallest = min(smallest, float(gap.min()))
        del reference
        with Footprint(raw.shape) as current:
            terms = head.terms(h, read)
            got = from_terms(raw, read, terms, mask)
        other = from_terms(raw, read, terms, mask, tile=4096)
        require(
            previous.dense > 0
            and current.dense == 0
            and current.maximum <= 8192 * len(raw),
            "allocation regression",
        )
        counters = dict(
            original=previous.result(),
            candidate=current.result(),
            logits=list(raw.shape),
            dtype=str(raw.dtype),
            entries=read.ids.shape[-1],
        )
        if i == 0:
            counts = counters
        require(counters == counts, "geometry moved between tiles")
        ok = (ids == got.ids) & (ids == other.ids)
        match += int(ok.sum())
        total += len(ids)
        error = max(
            error, *(float((score - out.log_prob).abs().max()) for out in (got, other))
        )
        del raw
    return dict(
        tokens=total,
        match=match,
        max_abs_log_error=error,
        within_4e_minus_5=ties,
        minimum_gap=smallest,
        tile_observation=counts,
        eligible=match == total and error < 2e-5,
    )


def run(root, pilot, arm):
    require(torch.get_num_threads() == 1 and arm in qualify.ARMS, "wrong environment")
    inputs, pin = qualify.sources(pilot)
    require(len(inputs) == 3, "wrong training sample")
    net, _ = qualify.models(root, arm)
    with (
        torch.inference_mode(),
        torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False),
    ):
        records = [
            verify(net, torch.from_numpy(x.astype(np.int64))[None, :]) for x in inputs
        ]
    return dict(
        arm=arm,
        reader=qualify.binding(arm)["identity"],
        training=pin,
        split="train",
        docs=len(records),
        tokens=sum(r["tokens"] for r in records),
        matched=sum(r["match"] for r in records),
        near_tie=sum(r["within_4e_minus_5"] for r in records),
        min_gap=min(r["minimum_gap"] for r in records),
        max_error=max(r["max_abs_log_error"] for r in records),
        eligible=all(r["eligible"] for r in records),
        observations=[r["tile_observation"] for r in records],
        implementation={
            f: sha(HERE / f) for f in ("__init__.py", "audit.py", "DESIGN.md")
        },
        environment=dict(torch=str(torch.__version__), autocast="cpu-bf16", threads=1),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(allow_abbrev=False)
    for k in ("root", "pilot"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--arm", choices=qualify.ARMS, required=True)
    print(
        json.dumps(
            run(**vars(p.parse_args())), indent=2, sort_keys=True, allow_nan=False
        )
    )
