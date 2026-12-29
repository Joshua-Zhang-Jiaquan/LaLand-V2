from copy import deepcopy
from dataclasses import replace
import hashlib
from pathlib import Path
import random
import struct
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from data import PANEL, TOKENIZER
from training import objective, targets
from training.config import Recipe, INVENTORY
from confirmation_schedule import plan, runtime, audit


def test_full_physical_inventory_and_independent_order_bytes():
    before = random.getstate()
    report = audit.census()
    assert random.getstate() == before
    assert report["isolated_keys"] == 4 * (1 + 111 + 2 * 329776)
    assert report["shared_between_logical_seeds"] == 0
    assert report["old_shared_row_keys"] == {"42-43": 317998, "43-44": 317998, "42-44": 306220}
    assert all(
        row["moved_updates"] > 11500 and row["moved_rows"] > 329000
        for row in report["differences"].values()
    )
    assert report["per_run"]["plain"] == 247332
    assert report["per_run"]["linked"] == 82444
    for expected in report["receipts"]:
        # This digest commits addresses as consumed, independently of seed tags.
        h = hashlib.sha256(b"paired-physical-inputs-v1\0" + bytes.fromhex(INVENTORY))
        order = plan.Schedule(expected["phase"], expected["seed"])
        for key in plan.PARTS:
            p = order.bundle(key[0])
            assert len(p.indices) == key[2] * key[3]
            h.update(struct.pack("<4I", *key))
            h.update(np.asarray(p.indices, dtype="<u4").tobytes())
        assert h.hexdigest() == expected["order"]


@pytest.mark.parametrize(
    "phase,label",
    [
        ("screen", 42),
        ("confirmation", 45),
        ("transfer", 42),
        ("transfer", 45.0),
        ("confirmation", 40),
    ],
)
def test_unregistered(phase, label):
    with pytest.raises(ValueError):
        plan.Schedule(phase, label)


class Fake:
    """Each physical row has a unique observable marker and its own in-row evidence."""

    def __init__(self, start):
        self.width, b, count = plan.BUNDLES[start]
        self.path = Path("screen" if start == 1 else f"part-{start:05d}")
        self.info = dict(tokenizer=TOKENIZER, dev=PANEL if start == 1 else None)
        self.rows = []
        self.tags = {}
        self.x = SimpleNamespace(shape=(b * count, self.width))
        for j in range(b * count):
            task = "span" if j % 4 == 0 else "plain"
            linked = task == "span"
            row = dict(task=task, domain=j % 7, answers=[[256, 260]] if linked else [])
            shift = 9 if start == 1 else 0
            links = (
                [
                    dict(
                        query_start=160 + shift,
                        answer=[256 + shift, 260 + shift],
                        evidence=[16 * (j % 9)],
                    )
                ]
                if linked
                else []
            )
            if start == 1:
                row["slot"] = j
                if linked:
                    self.tags[j] = dict(task=task, links=links)
            else:
                row["annotations"] = links
            self.rows.append(row)

    def get(self, index):
        y = np.zeros(self.width, dtype=np.bool_)
        for a, b in self.rows[index]["answers"]:
            y[a:b] = True
        return np.full(self.width, index + 1, dtype="int64"), y


@pytest.mark.parametrize("start,packed", [(1, True), (129, True), (8834, False), (8835, False)])
def test_worker_alignment_and_native_targets(start, packed):
    schedule = plan.Schedule("confirmation", 42)
    raw = Fake(start)
    view = runtime.OrderedBundle(schedule, start, raw)
    cfg = Recipe(id="c23-latent-s42", steps=11778, model="research", seed=42)
    decoder = Recipe(
        id="c34-dense-s42",
        steps=11778,
        model="controls",
        seed=42,
        architecture=dict(family="dense"),
    )
    width, b, n = plan.BUNDLES[start]
    step = start + n - 1
    begin = (n - 1) * b
    rows = view.rows[begin : begin + b]
    batch = objective.Batch.from_rows(rows, width)
    assert (batch.plain, batch.labels) == (3 * b // 4, b)
    original_rows = [view.part.indices[begin + i] for i in range(b)]
    assert len({j // b for j in original_rows}) == 1
    assert all(rows[j] is raw.rows[orig] for j, orig in enumerate(original_rows))
    labels = targets.evidence(rows, width, raw.tags)
    for j, physical in enumerate(original_rows):
        assert labels[j, 8, 0] == (physical % 9 if physical % 4 == 0 else -1)
    before = torch.get_rng_state()
    visited = []
    for rank in range(8):
        for ix in objective.placements(rows, rank, 8, packed):
            visited.extend(ix)
            data, linked, latent = runtime.inputs(view, begin, ix, step, "cpu", cfg)
            x, mask, t, weight = data
            assert x[:, 0].tolist() == [original_rows[j] + 1 for j in ix]
            assert latent == [schedule.row_key("latent", step, j) for j in ix]
            for k, j in enumerate(ix):
                original = original_rows[j]
                _, a = raw.get(original)
                want = objective.corruption(
                    x[k : k + 1],
                    torch.from_numpy(a[None]),
                    schedule.row_key("corruption", step, j),
                )
                for got, ref in zip((mask, t, weight), want, strict=True):
                    assert torch.equal(got[k : k + 1], ref)
                assert bool(linked[k]) == (original % 4 == 0)
            ar, ar_labels, ar_keys = runtime.inputs(view, begin, ix, step, "cpu", decoder)
            assert torch.equal(ar[0], x) and torch.equal(ar_labels, linked) and ar_keys == latent
            assert not bool(ar[1].any())
    assert sorted(visited) == list(range(b))
    assert torch.equal(before, torch.get_rng_state())
    # A fresh bundle reconstructed at a nonzero update has the same addresses.
    resumed = runtime.OrderedBundle(schedule, start, raw)
    left = runtime.inputs(view, begin, [0, b - 1], step, "cpu", cfg)
    right = runtime.inputs(resumed, begin, [b - 1, 0], step, "cpu", cfg)
    assert all(torch.equal(a, b.flip(0)) for a, b in zip(left[0], right[0], strict=True))
    assert left[2] == right[2][::-1]
    with pytest.raises(ValueError, match="cursor"):
        runtime.inputs(view, begin, [0], step + 1, "cpu", cfg)


def test_reject_split_shape_or_batch_drift():
    s = plan.Schedule("confirmation", 43)
    r = Fake(129)
    r.path = Path("long-dev")
    with pytest.raises(ValueError, match="verified training"):
        runtime.OrderedBundle(s, 129, r)
    r.path = Path("part-00129")
    r.info["dev"] = "constructed"
    with pytest.raises(ValueError, match="verified training"):
        runtime.OrderedBundle(s, 129, r)
    r.info["dev"] = None
    r.rows[0]["answers"] = []
    with pytest.raises(ValueError, match="unbalanced"):
        runtime.OrderedBundle(s, 129, r)
    p = s.bundle(129)
    for mutate in ([p.indices[0]] * len(p.indices), p.indices[1:] + p.indices[:1]):
        with pytest.raises(ValueError, match="mixed"):
            replace(p, indices=tuple(mutate))


def test_new_binding_cannot_reuse_a_legacy_or_cross_seed_receipt():
    s = plan.Schedule("confirmation", 42)
    cfg = Recipe(id="c23-latent-s42", steps=8834, model="research")
    assert not s.accepts(replace(cfg, id="s23-latent-s42"))
    assert not s.accepts(replace(cfg, seed=43))
    large = replace(cfg, id="t23-latent-s45", seed=45, architecture=dict(size="1b"))
    assert plan.Schedule("transfer", 45).accepts(large)
    assert not plan.Schedule("transfer", 45).accepts(
        replace(large, architecture=dict(size="200m"))
    )
    expected = plan.receipt(s)
    intent = dict(
        inventory=INVENTORY,
        stage="confirmation",
        runs={"42": dict(order=expected["order"], candidate=cfg.id)},
    )
    assert plan.bind(s, cfg, intent, "candidate", expected) == expected
    for mutate in (
        lambda r: r.update(seed=43),
        lambda r: r.update(order=plan.order_id(plan.Schedule("confirmation", 43))),
        lambda r: r["generators"].update(initialization=42),
        lambda r: r.update(source="0" * 64),
    ):
        bad = deepcopy(expected)
        mutate(bad)
        with pytest.raises(ValueError):
            plan.bind(s, cfg, intent, "candidate", bad)
    torch.manual_seed(42)
    screen = torch.randn(32)
    for label in (42, 43, 44):
        seed = plan.Schedule("confirmation", label).root("initialization")
        torch.manual_seed(seed)
        candidate = torch.randn(32)
        torch.manual_seed(seed)
        assert torch.equal(candidate, torch.randn(32))
        assert not torch.equal(candidate, screen)
