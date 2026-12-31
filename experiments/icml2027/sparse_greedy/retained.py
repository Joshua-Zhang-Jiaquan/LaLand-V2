"""Measure simultaneous output storage at ATen boundaries under inference mode."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.multiprocessing.reductions import StorageWeakRef
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

from donor_65.members import require, sha, read
from pointer_posterior import qualify
from . import audit, from_terms


class LiveOutputs(TorchDispatchMode):
    """Keep C++ weak references to storages, never strong references to the tensors."""

    def __init__(self, shape):
        super().__init__()
        self.shape = tuple(shape)
        self.live = {}
        self.events = 0
        self.dense = 0
        self.bytes = self.peak_bytes = self.peak_elements = self.allocations = 0
        self.max_tensor = 0

    def observe(self):
        self.live = {key: row for key, row in self.live.items() if not row[0].expired()}
        total = sum(n for _, n, _ in self.live.values())
        elements = sum(m for _, _, m in self.live.values())
        self.peak_bytes = max(self.peak_bytes, total)
        self.peak_elements = max(self.peak_elements, elements)
        return total

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        self.observe()
        old = {
            x.untyped_storage().data_ptr()
            for x in tree_leaves((args, kwargs))
            if isinstance(x, torch.Tensor) and x.numel()
        }
        result = func(*args, **kwargs)
        self.events += 1
        for x in tree_leaves(result):
            if not isinstance(x, torch.Tensor) or not x.numel():
                continue
            store = x.untyped_storage()
            addr = store.data_ptr()
            if addr in old or addr in self.live:
                continue
            self.allocations += 1
            self.max_tensor = max(self.max_tensor, x.numel())
            self.bytes += store.nbytes()
            self.dense += int(tuple(x.shape) == self.shape)
            require(
                store.nbytes() % x.element_size() == 0, "unaccounted partial element"
            )
            self.live[addr] = (
                StorageWeakRef(store),
                store.nbytes(),
                store.nbytes() // x.element_size(),
            )
        self.observe()
        return result

    def check_and_report(self, original):
        prior = dict(
            largest_new_tensor_elements=self.max_tensor,
            cumulative_new_output_bytes=self.bytes,
            vocabulary_matrix_outputs=self.dense,
            dispatches=self.events,
        )
        require(prior == original, "different trace from original check")
        return dict(
            peak_visible_elements=self.peak_elements,
            peak_visible_bytes=self.peak_bytes,
            counted_output_storages=self.allocations,
        )


def verify(net, x, prior):
    labels = x[:, -256:].reshape(1, 8, 32)
    prefix = net.commit(x[:, :-256])
    rot = net.rotation(labels, x.shape[1] - 256)
    plan, bank, *_ = net.prepare(labels, rot, False, False, prefix)
    h, _, _ = net.denoise(labels, labels.new_ones(labels.shape[:2]), rot, plan, bank)
    readout = bank[5]
    head = net.copy_head
    slots = torch.arange(256).reshape_as(labels)
    records = []
    changes = []
    for i in range(4):
        mask = (slots // 64) == i
        raw = net.logits(h[mask])
        with LiveOutputs(raw.shape) as previous:
            reference = head.combine(raw, h, readout, mask)
            baseline, ids = reference.max(-1)
        del reference
        with LiveOutputs(raw.shape) as current:
            terms = head.terms(h, readout)
            chosen = from_terms(raw, readout, terms, mask)
        # The original maximum over both tiles also includes an untraced 4096-entry pass.
        other = from_terms(raw, readout, terms, mask, tile=4096)
        for output in (chosen, other):
            require(torch.equal(output.ids, ids), "ID drift")
            changes.append(float((output.log_prob - baseline).abs().max()))
        del output, other
        records.append(
            {
                k: obj.check_and_report(prior[k])
                for k, obj in (("original", previous), ("candidate", current))
            }
        )
        del terms, chosen, ids, baseline, raw
    return records, max(changes)


def run(root, pilot, arm):
    require(arm in qualify.ARMS and torch.get_num_threads() == 1, "wrong runtime")
    expected = {
        "F1": "2ded25eae890893b3ff31a715c3b1796c5f8946fb3ca44aff05314161838d4ba",
        "F2": "c63275ce44e22afbad76078fadd0d901f52b2014d6a4411c426b226df9f32014",
    }[arm]
    receipt = read(audit.HERE / f"evidence/{arm.lower()}-8834.json", expected)
    inputs, pin = qualify.sources(pilot)
    require(
        pin == receipt["training"]
        and qualify.binding(arm)["identity"] == receipt["reader"]
        and receipt["implementation"]
        == {k: sha(audit.HERE / k) for k in ("__init__.py", "audit.py", "DESIGN.md")},
        "wrong inputs",
    )
    net, _ = qualify.models(root, arm)
    rows = []
    peak = 0.0
    with (
        torch.inference_mode(),
        torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False),
    ):
        for x, prior in zip(inputs, receipt["observations"], strict=True):
            output, change = verify(
                net, torch.from_numpy(x.astype(np.int64))[None], prior
            )
            rows.extend(output)
            peak = max(peak, change)
    require(
        len(rows) == 12 and peak == receipt["max_error"],
        "unreproduced original measurements",
    )
    return dict(
        arm=arm,
        prior=expected,
        implementation=sha(Path(__file__)),
        split="train",
        tiles=len(rows),
        positions=768,
        ranges={
            k: {
                m: [min(x[k][m] for x in rows), max(x[k][m] for x in rows)]
                for m in values
            }
            for k, values in rows[0].items()
        },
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
