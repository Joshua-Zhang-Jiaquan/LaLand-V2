"""Exercise the actual frozen scorers on CPU tensors and fabricated metadata only."""

from collections import Counter
from dataclasses import asdict
import json

import numpy as np
import pytest
import torch

from campaign import matrix
from evaluation.long_context import digest, is_hash
from packed_suffix.tests.test_scoring import setup_case
from suffix_profile import capture, protocol as p
from suffix_profile.__main__ import parser


def synthetic_side(i):
    label = p.LABELS[i]
    spec = matrix.experiment(label, matrix.catalog("17-lexical")[label], "a1r1-w5")
    recipe = p.config.Recipe(**spec["config"])
    return dict(
        sha256=digest(["fabricated", i]),
        recipe=recipe.fixed(),
        step=512,
        config=asdict(p.architecture.preset(**spec["config"]["architecture"])),
        tokens=268435456,
        world=8,
        seed=42,
        source=p.TRAINER,
        release_sha256=p.RELEASE,
        screen=p.frozen.diagnose.SCREEN,
        long_dev=p.config.LONG_DEV,
        inventory=p.frozen.INVENTORY,
        annotations=None,
    )


def test_canonical_recipes_and_source(monkeypatch):
    assert is_hash(p.source_id())
    for i in range(4):
        side = synthetic_side(i)
        p.validate(side, i, side["sha256"])
        recipe = p.config.Recipe(steps=512, **side["recipe"])
        with torch.device("meta"):
            model = recipe.build()
        assert sum(x.numel() for x in model.parameters()) == p.PARAMETERS[i]
    monkeypatch.setattr(p, "PACKED", "0" * 64)
    with pytest.raises(ValueError):
        p.source_id()


@pytest.mark.parametrize(
    "key",
    [
        "step",
        "tokens",
        "seed",
        "split",
        "sha256",
        "release_sha256",
        "source",
        "config",
        "recipe",
        "world",
        "annotations",
    ],
)
def test_wrong_receipts(key):
    side = synthetic_side(0)
    pin = side["sha256"]
    edits = {
        "step": 128,
        "tokens": 128,
        "seed": 1,
        "split": "confirmation",
        "world": 1,
        "recipe": synthetic_side(1)["recipe"],
        "config": synthetic_side(2)["config"],
    }
    side[key] = edits.get(key, digest("wrong"))
    with pytest.raises(ValueError):
        p.validate(side, 0, pin)


def test_cli_order_and_real_loader_binding(tmp_path, monkeypatch):
    sides = [synthetic_side(i) for i in range(4)]
    paths = []
    for i, side in enumerate(sides):
        path = tmp_path / p.ARMS[i] / "step-000512.pt"
        path.parent.mkdir()
        path.touch()
        path.with_suffix(".json").write_text(json.dumps(side))
        paths.append(path)
    pins = [r["sha256"] for r in sides]
    args = parser().parse_args(
        ["--data", "root", "--checkpoint", *map(str, paths), "--sha256", *pins, "--out", "new"]
    )
    assert p.inputs(args.checkpoint, args.sha256) == sides
    with pytest.raises(ValueError):
        p.inputs(paths, pins[::-1])
    with pytest.raises(ValueError):
        p.inputs(paths[::-1], pins[::-1])
    with pytest.raises(ValueError):
        p.pins([pins[0]] * 4)
    with pytest.raises(ValueError):
        p.pins(pins[:3])
    ident = p.identity(0, pins[0])
    for k in ("recipe", "config", "release"):
        ident.pop(k)
    cfg = p.architecture.preset(**sides[0]["recipe"]["architecture"])

    class Standin(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.bos = torch.zeros(1)
            self.cfg = cfg

    instance = Standin().eval()
    monkeypatch.setattr(p.frozen, "load", lambda *args: (instance, ident))
    assert p.load(paths[0], tmp_path, torch.device("cpu"), 0, sides[0], 0) is instance
    ident["parameters"] += 1
    with pytest.raises(ValueError):
        p.load(paths[0], tmp_path, torch.device("cpu"), 0, sides[0], 0)


@pytest.mark.parametrize(
    "hierarchy,loop", [(True, False), (True, True), (False, False), (False, True)]
)
def test_original_code_and_token_capture_agree(hierarchy, loop):
    opts = dict(hierarchy=hierarchy)
    if loop:
        opts.update(refinement="deterministic", rounds=2)
    model, x = setup_case(n=320, **opts)
    saved = (p.native._metrics, p.native._block_scores, p.scorer.losses)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        hook = []
        rows, traces = capture.batch(model, x, on_method=hook.append)
        assert hook == list(p.METHODS)
        for method, observed, trace in zip(p.METHODS, rows, traces, strict=True):
            assert capture.call(model, x, method) == observed
            for r, row in enumerate(observed):
                assert row["nll"] == pytest.approx(trace["ce"][r].mean(), abs=2e-6)
                assert row["first"] == pytest.approx(trace["ce"][r, ::32].mean(), abs=2e-6)
                assert row["masked"] == pytest.approx(trace["masked"][r].mean(), abs=2e-6)
                assert row["accuracy"] == trace["correct"][r].mean()
        assert set(traces.dtype.names) == {"ce", "masked", "correct", "changed"}
        assert not traces["changed"][0].any()
        assert np.array_equal(traces["ce"][0, :, ::32], traces["masked"][0, :, ::32])
        assert saved == (p.native._metrics, p.native._block_scores, p.scorer.losses)
        assert all(v.grad is None for v in model.parameters())
        with pytest.raises(ValueError):
            capture.call(model, x, 32)


def test_no_order_or_position_bias_and_exact_development_sharding():
    seen = set()
    for rank in range(p.WORLD):
        for d, s in p.starts(rank):
            for j in range(s, s + 2):
                assert (d, j) not in seen
                seen.add((d, j))
        for i in range(4):
            for l in range(2):
                sequence = list(p.trials(i, l, rank))
                assert len(sequence) == 210
                for method in range(5):
                    assert len([r for r, _, m in sequence if r < 0 and m == method]) == 2
                for d in range(4):
                    rows = [
                        [m for rep, b, m in sequence if b // 4 == d and rep == j]
                        for j in range(p.REPEATS)
                    ]
                    assert all(sorted(r) == list(range(5)) for r in rows)
                    assert all(set(Counter(r[t] for r in rows).values()) == {2} for t in range(5))
                    pairs = Counter(pair for row in rows for pair in zip(row, row[1:]))
                    assert len(pairs) == 20 and set(pairs.values()) == {2}
    assert seen == {(d, i) for d in range(4) for i in range(64)}
