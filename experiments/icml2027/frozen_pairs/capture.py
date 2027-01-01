"""Reconstruct the published plain P2 once and freeze two label-free value features."""

from argparse import ArgumentParser
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np
import torch
from torch.nn import functional as F

from confirmation_training.binding import bind
from cycle_two.reader import rms
from equality_probe import run as base
from equality_probe.design import LABELS
from equality_probe.summary import read
from iterative.reader import flatten_heads
from page_comparison.reader import compare

from . import _fresh, _write
from .protocol import SOURCE, cases, identity, need, score


class Observation(NamedTuple):
    raw: torch.Tensor
    pooled: torch.Tensor
    pages: torch.Tensor
    logits: torch.Tensor


def _pool(bias, values, valid):
    """Observe each normalized side inside the original page comparator before combination."""
    sides = []

    def observe(x):
        pooled = rms(x)
        sides.append(pooled[:, -1, :, 0].clone())
        return pooled

    _, complete = bind(compare, rms=observe)(bias, values, valid, "sum")
    need(len(sides) == 1 and complete[:, -1].all(), "incomplete final pair")
    return sides[0]


def _check_pages(pages, blocks):
    last = pages[:, -1]
    need(
        pages.dtype == torch.long
        and pages.shape == (4, blocks.size(1), 2)
        and (last >= 0).all()
        and (last < 2 * (blocks.size(1) - 1) - 1).all()
        and (last[:, 0] != last[:, 1]).all(),
        "expected two distinct pages older than the recent query",
    )
    return last


@torch.no_grad()
def extract(net, q, *, future=False, reverse=False):
    """Use only the model, generated IDs, fixed noise and the execution permutation."""
    order = q.order[::-1] if reverse else q.order
    need(not net.training and sorted(order) == list(range(4)), "wrong model or permutation")
    restore = torch.tensor(order).argsort()
    blocks = torch.tensor([list(q.rows[i]) for i in order], dtype=torch.long).view(4, -1, 32)
    if future:
        blocks[:, -1] = torch.arange(32) + 1
    rot = net.rotation(blocks)
    diag = {"no_copy": True}
    seen = []

    def record(_module, args, output):
        need(args[6] is None, "unexpected teacher")
        seen.append((args[1], output[0][1]))

    handle = net.refiner.register_forward_hook(record)
    try:
        plan, bank, pages, aux, _ = net.prepare(
            blocks, rot, training_labels=False, diagnostics=diag, seeds=q.noise
        )
    finally:
        handle.remove()
    need(
        len(seen) == 1
        and seen[0][0] is bank
        and len(bank) == 5
        and aux is None
        and torch.equal(pages, diag["selected"])
        and "force" not in diag,
        "unexpected reader, memory or copy path",
    )
    _check_pages(pages, blocks)
    raw = flatten_heads(bank[2][:, -1:, :, 16:])[:, 0].unflatten(1, (2, 16))
    pooled = _pool(seen[0][1], bank[2], bank[3])
    h = net.denoise(blocks, None, rot, plan, bank)[0]
    logits = net.score_slots(h, bank, (slice(None), -1, 0), copy=False)
    need(
        raw.shape == (4, 2, 16, 16)
        and pooled.shape == (4, 2, 16)
        and logits.shape == (4, 96)
        and all(
            x.device.type == "cpu"
            and x.dtype == torch.float32
            and not x.requires_grad
            and torch.isfinite(x).all()
            for x in (raw, pooled, logits)
        ),
        "invalid detached P2 observation",
    )
    return Observation(*(x.index_select(0, restore) for x in (raw, pooled, pages, logits)))


@torch.no_grad()
def _reference(net, case, observation, mode):
    """Audit against ordinary fit-time inference and a direct gather from the full archive."""
    q = case.q
    restore = torch.tensor(q.order).argsort()
    calls = []

    def prepare(blocks, rot, **options):
        outcome = net.prepare(blocks, rot, **options)
        _, bank, pages, aux, carry = outcome
        calls.append(True)
        need(len(bank) == 5 and aux is None, "ordinary inference used labels or copy")
        full = torch.tensor([list(q.rows[i]) for i in q.order], dtype=torch.int32)
        need(torch.equal(carry.copy_ids.dense().flatten(1), full), "different full input")
        if mode == "intact":
            last = _check_pages(pages, blocks)
            archive = carry.values.dense()
            values = archive[torch.arange(4)[:, None], last].transpose(2, 3).flatten(3)
            need(
                torch.equal(pages[restore], observation.pages)
                and bank[3][:, -1, 16:].all()
                and torch.equal(values[restore], observation.raw),
                "different addresses or selected archive values",
            )
        else:
            need(
                mode == "no_memory"
                and (pages == -1).all()
                and all(torch.count_nonzero(x).item() == 0 for x in bank),
                "memory removal left a read path",
            )
        return outcome

    view = SimpleNamespace(
        cfg=net.cfg,
        prepare=prepare,
        rotation=net.rotation,
        denoise=net.denoise,
        score_slots=net.score_slots,
    )
    # base.predict only uses expected in its hit check after prediction.
    z, hits = base.predict(view, q, mode, expected=case.pages)
    need(calls == [True] and hits == [mode == "intact"] * 4, "selection mismatch")
    if mode == "intact":
        need(torch.equal(z, observation.logits), "capture changed the ordinary prediction")
    return z, hits


def _scores(source):
    rows = {}
    for r in source["records"]:
        if r["mode"] in ("intact", "no_memory"):
            rows[r["length"], r["family"], r["mode"]] = r
    for r in source["binding"]["rows"]:
        rows["binding", r["layout"], r["query"], r["mode"]] = r
    need(len(rows) == 192, "incomplete reference scores")
    return rows


def _replay(records, case, mode, z, hits):
    if case.split == "fit":
        return
    key = (
        ("binding", case.group, case.query, mode)
        if case.split == "binding"
        else (len(case.q.rows[0]) - 32, case.group, mode)
    )
    ref = records.pop(key)
    need(
        ref["digest"] == case.q.digest()
        and ref["hits"] == hits
        and ref["margin"] == (z[:, 91] - z[:, 90]).tolist()
        and ref["greedy"] == z.argmax(-1).tolist()
        and ref["nll"] == F.cross_entropy(z, torch.tensor(LABELS), reduction="none").tolist(),
        "frozen score replay failed",
    )


def _controls(net, q, observed, errors):
    for name, options in (("permutation", dict(reverse=True)), ("future", dict(future=True))):
        other = extract(net, q, **options)
        need(torch.equal(observed.pages, other.pages), "changed ordered addresses")
        for field in ("raw", "pooled", "logits"):
            delta = base.max_change(getattr(observed, field), getattr(other, field))
            if name == "future" and field != "logits":
                need(delta == 0.0, "features depend on current or future tokens")
            errors[name] = max(errors[name], delta)


def _freeze(record, proof, emit):
    need(
        all(
            record[k] == proof[k]
            for k in ("arm", "seed", "generated", "torch", "parameters", "before", "after")
        )
        and record["binding"]["panel"] == proof["binding"]
        and str(torch.__version__) == proof["torch"]
        and base.EXPECTED == proof["generated"],
        "incorrect plain P2 source",
    )
    net = base.model_for("P2")
    need(
        base.signature(net) == proof["before"]
        and sum(p.numel() for p in net.parameters()) == proof["parameters"],
        "wrong initialization",
    )
    training = base.fit(net, emit)
    need(
        len(training["losses"]) == 192
        and not training["misses"]
        and training == record["training"]
        and base.signature(net) == proof["after"],
        "changed P2 training trajectory",
    )
    net.eval().requires_grad_(False)
    # Tensor-only in-memory checkpoint. The generated nonpersistent basis is checked separately.
    state = {k: x.detach().clone() for k, x in net.state_dict().items()}
    restored = base.model_for("P2")
    restored.load_state_dict(state, strict=True)
    restored.eval().requires_grad_(False)
    buffers = dict(restored.named_buffers())
    need(
        base.signature(restored) == proof["after"]
        and set(buffers) == set(dict(net.named_buffers()))
        and all(torch.equal(buffers[k], x) for k, x in net.named_buffers())
        and all(p.grad is None for model in (net, restored) for p in model.parameters()),
        "incomplete restoration",
    )
    return net, restored


@torch.no_grad()
def _panel(net, restored, record, emit):
    records = _scores(record)
    errors = dict(permutation=0.0, future=0.0, no_memory=0.0)
    raw, pooled, selected = [], [], []
    for case in cases():
        result = extract(restored, case.q)
        for mode in ("intact", "no_memory"):
            z, hits = _reference(net, case, result, mode)
            _replay(records, case, mode, z, hits)
            if mode == "no_memory":
                errors[mode] = max(errors[mode], (z.amax(0) - z.amin(0)).max().item())
        _controls(restored, case.q, result, errors)
        need(max(errors.values()) <= 2e-5, "failed frozen pair control")
        raw.append(result.raw)
        pooled.append(result.pooled)
        selected.append(result.pages[:, -1].tolist())
        if not len(raw) % 32:
            emit(f"{len(raw)}/288 quartets verified")
    need(not records and len(raw) == 288, "incomplete panel")
    # Score only after every detached feature is fixed. No page labels enter extract().
    bits, labels = [], []
    for case, pages in zip(cases(), selected, strict=True):
        values, targets = score(case, pages)
        bits.extend(values)
        labels.extend(targets)
    arrays = dict(
        raw=torch.cat(raw).numpy().astype("<f4", copy=False),
        pooled=torch.cat(pooled).numpy().astype("<f4", copy=False),
        bits=np.asarray(bits, dtype=np.uint8),
        labels=np.asarray(labels, dtype=np.uint8),
    )
    return arrays, dict(quartets=len(raw), replayed_scores=192, max_error=errors)


def capture(source, expected, out, emit):
    _fresh(out)
    need(
        expected == SOURCE
        and source.resolve(strict=True) == source
        and source.is_file()
        and torch.get_num_threads() == 1
        and not torch.cuda.is_initialized()
        and torch.get_default_dtype() == torch.float32
        and torch.get_default_device().type == "cpu",
        "expected the published witness on one CPU thread",
    )
    torch.use_deterministic_algorithms(True)
    proof = identity()
    record = read(source, expected)
    net, restored = _freeze(record, proof, emit)
    arrays, audit = _panel(net, restored, record, emit)
    need(
        all(base.signature(model) == proof["after"] for model in (net, restored)),
        "frozen reader changed during observation",
    )
    return _write(out, arrays, audit, proof)


def main():
    cli = ArgumentParser(allow_abbrev=False, description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--sha256", required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    print(
        capture(args.source, args.sha256, args.out, lambda x: print(x, file=sys.stderr, flush=True))
    )


if __name__ == "__main__":
    main()
