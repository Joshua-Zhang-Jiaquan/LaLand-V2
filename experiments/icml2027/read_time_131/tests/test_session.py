"""Causal clock and treatment checks without trained weights or GPU access."""

import math

import numpy as np
import pytest
from iterative.reader import feedback_enabled
from dual_greedy import Emission
import dual_greedy.f2
import read_time_131 as study


class FakeF2:
    vocab = 8192

    def __init__(self, net):
        self.position = 0
        self.flags = []

    def prefill(self, ids):
        self.flags.append(self.net.n == 2)
        self.history = list(ids)
        self.position = len(self.history)

    def emit(self):
        self.flags.append(self.net.n == 2)
        return Emission(np.zeros(self.vocab), (), (), (), 0.0, -math.inf)

    def append(self, token):
        self.flags.append(self.net.n == 2)
        self.history.append(token)
        self.position += 1


@pytest.mark.parametrize("key", tuple(study.CONFIG))
def test_early_match_relative_neural_offset_and_restoration(monkeypatch, key):
    monkeypatch.setattr(dual_greedy.f2, "F2", FakeF2)
    x, y = study.fixture()
    w, n = study.CONFIG[key]
    previous = feedback_enabled.set(n == 1)
    try:
        s = study.Session(None, x, key)
        neural = s.reader.base
        assert neural.history == x[-w:] and neural.position == w
        assert s.index.position == s.reader.position == study.PREFIX
        assert tuple(s.index.lookup()) == ((48, y[0], 16),)
        generated = list(s.generate(4))
        assert [z.id for z in generated] == y[:4]
        assert [z.position for z in generated] == list(
            range(study.PREFIX, study.PREFIX + 4)
        )
        other = list(s.teacher_forced(y[4:10]))
        assert neural.history == x[-w:] + y[:10]
        assert all(z.id == z.greedy and z.lexical for z in generated + other)
        assert s.index.position == s.reader.position == study.PREFIX + 10
        assert neural.flags == [n == 2] * 21
        assert feedback_enabled.get() is (n == 1)
    finally:
        feedback_enabled.reset(previous)


def test_exhaustion_and_wrong_prefix(monkeypatch):
    monkeypatch.setattr(dual_greedy.f2, "F2", FakeF2)
    x, y = study.fixture()
    for ids in (x[:-1], x + [5], [-1] + x[1:]):
        with pytest.raises(ValueError):
            study.Session(None, ids, "A")
    with pytest.raises(ValueError):
        study.Session(None, x, "E")
    s = study.Session(None, x, "B")
    assert len(list(s.teacher_forced(y * 4))) == 256
    with pytest.raises(ValueError):
        next(s.generate(1))
    assert s.index.position == study.WIDTH


def test_exception_restores_context(monkeypatch):
    class Bad(FakeF2):
        def emit(self):
            assert self.net.n == 1
            raise ArithmeticError

    monkeypatch.setattr(dual_greedy.f2, "F2", Bad)
    x, _ = study.fixture()
    s = study.Session(None, x, "A")
    with pytest.raises(ArithmeticError):
        next(s.generate(1))
    assert feedback_enabled.get() and s.index.position == study.PREFIX


def test_synthetic_provenance():
    study.validate()
    x, y = study.fixture()
    assert (
        study.verify_fixture(x, y)
        == "005b9a81009c731b934b0861159b6f7db84669973232cf6eb8e71dcb78fa7bbb"
    )
    with pytest.raises(ValueError):
        study.verify_fixture(x, [0] + y[1:])


def measurement():
    observed = {}
    rows = []
    for a, (w, n) in study.CONFIG.items():
        observed[a] = dict(
            prefix=w,
            lexical=study.PREFIX,
            accepted=64,
            active=64,
            prefill_queries=0,
            decode_queries=2 * n,
            posterior_nll=2.0,
            signature=a.lower() * 64,
        )
    for i, r in enumerate(study.ORDERS):
        rows.append(
            [
                dict(
                    key=k,
                    signature=observed[k]["signature"],
                    cpu=[i + 1] * 3,
                    wall=[5 - i] * 3,
                )
                for k in r
            ]
        )
    return dict(
        device="cpu",
        split="synthetic",
        threads=1,
        batch=1,
        seed=42,
        measured=rows,
        observed=observed,
        report=study.summarize(observed, rows),
    )


@pytest.mark.parametrize(
    "field",
    (
        "active",
        "prefix",
        "signature",
        "decode_queries",
        "clock",
        "position",
        "aggregate",
    ),
)
def test_audit_rejects_changed_run(field):
    r = measurement()
    assert study.proof(r) == r["report"]
    if field == "clock":
        r["measured"][1][3]["wall"][1] = 1
    elif field == "position":
        r["measured"][2].reverse()
    elif field == "aggregate":
        r["report"]["cpu"]["pairs"]["D_over_A"]["total"]["median"] = 1.1
    elif field == "signature":
        r["observed"]["C"][field] = "a" * 64
    else:
        r["observed"]["C"][field] -= 1
    with pytest.raises(ValueError):
        study.proof(r)


@pytest.mark.parametrize("n", (1, 2))
def test_real_reader_execution(n):
    import torch
    from cycle_four import model
    from dual_greedy.f2 import F2
    from read_time_131.run import meter
    from reader_cost import calls

    torch.manual_seed(42)
    torch.set_num_threads(1)
    net = model.make("F2", "tiny").eval()
    base = F2(net)
    base.net = study.QueryView(net, n)
    x = list(range(64))
    y = list(range(40))

    def exercise(r):
        r.prefill(x)
        obs = []
        for t in y:
            z = r.emit()
            obs.append((z.logits, z.pointer))
            r.append(t)
        return obs

    with torch.inference_mode():
        with meter(net) as counts:
            got = exercise(base)
        with calls(net, n) as control:
            want = exercise(F2(net))
    assert counts["query"] == control["query"] == 2 * n
    assert counts["reader"] == control["reader"] == 2
    for (a, b), (c, d) in zip(got, want, strict=True):
        assert np.array_equal(a, c) and b == d
