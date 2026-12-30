"""Generated inputs only. Long-distance checks operate on offsets alone."""

from itertools import combinations

import numpy as np
import pytest
from claim_capture import custody
from evaluation import long_context as mem


def _spec(doc, domain="english", depth=6):
    n, source = len(doc), mem._digest(doc)
    seed = mem.digest([mem.VERSION, "confirmation", domain, n, source, "binding"])
    return dict(
        domain=domain,
        span=n,
        depth=depth,
        source=source,
        families=mem.digest([mem.digest(["generated", domain])]),
        seed=int(seed[:8], 16),
        kind="constructed",
        split="confirmation",
    )


@pytest.fixture
def sample():
    doc = np.random.default_rng(42).integers(0, 4096, size=16384, dtype="<u4")
    spec = _spec(doc)
    prompts, target = custody.prepare(doc, spec=spec)
    return doc, spec, prompts, target


@pytest.mark.parametrize("domain", ("english", "chinese"))
def test_original_constructor_and_independent_verifier(domain, monkeypatch):
    doc = np.random.default_rng(17).integers(0, 1024, size=16384, dtype="<u4")
    spec = _spec(doc, domain, 0)
    original, answers, _, _ = mem.construct(doc, spec)
    prompts, target = custody.prepare(doc, spec=spec)
    assert prompts.shape == (5, len(doc) - 32) and prompts.dtype == np.dtype("<u4")
    assert np.array_equal(prompts, original)
    assert not np.shares_memory(doc, prompts)
    assert target == dict(
        prompt=mem._digest(original),
        answer=answers[0].tolist(),
        alternate=answers[2].tolist(),
        fixed=answers[3].tolist(),
    )
    assert all(type(v) is int for name in ("answer", "alternate", "fixed") for v in target[name])

    def unexpected(*args, **kwargs):
        raise AssertionError("verifier reused constructor")

    for name in ("construct", "_placement", "_bindings", "_digest"):
        monkeypatch.setattr(mem, name, unexpected)
    custody.verify(doc, prompts, target, spec=spec)


def test_geometry_is_metadata_only():
    for span in mem.CAPS:
        for depth in range(10):
            for seed in (0, 73, 2**32 - 1):
                a, b = np.random.default_rng(seed), np.random.default_rng(seed)
                p, later = custody._placement(span, depth, a)
                assert (p, later) == mem._placement(span, depth, b)
                assert a.integers(2**32) == b.integers(2**32)
                assert (span - 52 - p > 262144) == (span == 524288 and depth >= 5)
    custody._distance(524288, 4, 262143)
    custody._distance(524288, 5, 262145)
    with pytest.raises(ValueError):
        custody._distance(524288, 5, 262144)


def test_invalid_schedule_or_source(sample):
    doc, spec, _, _ = sample
    for patch in (
        dict(extra=1),
        dict(domain="math"),
        dict(domain="chinese"),
        dict(split="development"),
        dict(kind="natural"),
        dict(source="0" * 64),
        dict(families="bad"),
        dict(seed=spec["seed"] ^ 1),
        dict(seed=float(spec["seed"])),
        dict(depth=False),
        dict(depth=10),
        dict(span=16384.0),
    ):
        with pytest.raises(ValueError):
            custody.prepare(doc, spec={**spec, **patch})
    with pytest.raises(ValueError):
        custody.prepare(doc, spec={k: v for k, v in spec.items() if k != "kind"})
    changed = doc.copy()
    changed[-1] ^= 1
    for invalid in (doc[:-1], doc[None, :], doc.astype(">u4"), doc.astype("i4"), changed):
        with pytest.raises(ValueError):
            custody.prepare(invalid, spec=spec)
    changed[-1] = 248070
    with pytest.raises(ValueError):
        custody.prepare(changed, spec=_spec(changed))


def test_all_interventions_and_untouched_regions(sample):
    doc, spec, prompts, target = sample
    p, later = mem._placement(len(doc), spec["depth"], np.random.default_rng(spec["seed"]))

    def reject(changed):
        forged = dict(target, prompt=mem._digest(changed))
        with pytest.raises(ValueError):
            custody.verify(doc, changed, forged, spec=spec)

    for i, j in combinations(range(5), 2):
        changed = prompts.copy()
        changed[[i, j]] = prompts[[j, i]]
        reject(changed)
    for i in range(5):
        for pos in (0, p, p + 12, p + 16, p + 28, later, later + 12, -1):
            changed = prompts.copy()
            changed[i, pos] ^= 1
            reject(changed)
    for invalid in (prompts[:4], prompts[:, :-1], prompts.astype(">u4"), prompts.astype("i4")):
        reject(invalid)
    changed = prompts.copy()
    changed[0, 0] = 248070
    reject(changed)


def test_target_and_seeded_binding(sample):
    doc, spec, prompts, target = sample
    for name in ("answer", "alternate", "fixed"):
        ids = target[name]
        for bad in (
            ids[:-1],
            tuple(ids),
            ids[::-1],
            [False, *ids[1:]],
            [np.int64(ids[0]), *ids[1:]],
            [-1, *ids[1:]],
            [248070, *ids[1:]],
        ):
            with pytest.raises(ValueError):
                custody.verify(doc, prompts, {**target, name: bad}, spec=spec)
    for bad in (
        dict(target, extra=1),
        dict(target, prompt="0" * 64),
        dict(target, fixed=target["answer"]),
    ):
        with pytest.raises(ValueError):
            custody.verify(doc, prompts, bad, spec=spec)

    # An internally consistent replacement still violates the seeded selection.
    p, _ = mem._placement(len(doc), spec["depth"], np.random.default_rng(spec["seed"]))
    changed = prompts.copy()
    changed[[0, 2, 3, 4], p + 8 : p + 12] = target["answer"][::-1]
    forged = dict(target, answer=target["answer"][::-1], prompt=mem._digest(changed))
    with pytest.raises(ValueError):
        custody.verify(doc, changed, forged, spec=spec)


def test_constructor_drift_is_rejected(sample, monkeypatch):
    doc, spec, prompts, _ = sample
    _, answers, p, later = mem.construct(doc, spec)
    changed = prompts.copy()
    changed[2, -1] ^= 1
    for result in (
        (prompts, answers, p + 16, later),
        (prompts, answers, p, later - 16),
        (prompts, answers[:4], p, later),
        (prompts, (answers[0], answers[2], *answers[2:]), p, later),
        (prompts, (*answers[:4], answers[0]), p, later),
        (prompts, (answers[0].astype("i4"), *answers[1:]), p, later),
        (changed, answers, p, later),
    ):
        monkeypatch.setattr(mem, "construct", lambda *args: result)
        with pytest.raises(ValueError):
            custody.prepare(doc, spec=spec)


def test_selection_skips_degenerate_and_existing_draws():
    class Draws:
        count = 0

        def integers(self, *bounds, size):
            self.count += 1
            if self.count == 1:
                return np.zeros(size, dtype=int)
            return np.arange(size) % 64

        def choice(self, pool, size, replace):
            assert not replace
            pool = np.arange(pool) if type(pool) is int else pool
            order = pool[:size]
            return order if self.count == 2 else order[::-1]

    doc = np.arange(64, dtype="<u4")
    a, b = Draws(), Draws()
    observed = custody._selection(doc, a)
    expected = mem._bindings(doc, b)
    assert a.count == b.count == 3
    assert all(np.array_equal(x, y) for x, y in zip(observed, expected, strict=True))
