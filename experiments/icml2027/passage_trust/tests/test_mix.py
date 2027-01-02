"""Generated dense laws and independent probability-space posterior updates."""

from dataclasses import FrozenInstanceError
from math import exp, fsum, isfinite, log

import pytest

from calibrated_cache import Distribution
from passage_read.mix import State as Earlier
from passage_trust.mix import POLICIES, RATES, State


BASE = Distribution(.625, ((0, .1875), (1, .0625), (4, .125)))
NATIVE = (.05, .22, .06, .18, .36, .13)
HIST = ((1, .25), (2, .5), (3, .25))


@pytest.mark.parametrize("policy", POLICIES)
def test_dense_prefix_evidence_and_mass(policy):
    state = State(policy)
    prior = [.5, 1/6, 1/6, 1/6] if policy == "prior" else [.25] * 4
    products = [1.] * 4
    likelihood = 1.
    rates = (0., 1/128, 1/32, 1/8)
    sparse = [dict(BASE.atoms).get(i, 0.) for i in range(6)]
    base = [s + BASE.base * n for s, n in zip(sparse, NATIVE)]
    for t in range(256):
        assert state.step == t
        weights = [w * p for w, p in zip(prior, products)]
        posterior = [w / sum(weights) for w in weights]
        allowed = (t < 41 if policy == "prefix" else True)
        if policy in ("guard", "plain"):
            worst = sum(w * (1 - r) for w, r in zip(posterior, rates))
            allowed = posterior[0] / worst <= .5
        assert state.allow is allowed
        atoms = HIST if allowed and t % 13 else ()
        f = state.predict(BASE, atoms)
        assert type(f.rate) is float
        expected = sum(w * r for w, r in zip(posterior, rates)) if atoms else 0.
        assert f.rate == pytest.approx(expected, abs=3.e-15)
        choices = []
        for r in rates:
            dense = []
            for j, n in enumerate(NATIVE):
                h = dict(atoms).get(j, 0.)
                if not atoms:
                    q = base[j]
                elif policy == "plain":
                    q = (1 - r) * base[j] + r * h
                else:
                    q = sparse[j] + BASE.base * ((1 - r) * n + r * h)
                dense.append(q)
            choices.append(dense)
        predicted = [f.observe(j, -log(p)) for j, p in enumerate(NATIVE)]
        assert sum(exp(-loss) for loss, _ in predicted) == pytest.approx(1., abs=1.e-14)
        for j, (loss, _) in enumerate(predicted):
            q = sum(w * d[j] for w, d in zip(posterior, choices))
            assert loss == pytest.approx(-log(q), abs=1.e-14)
        y = (2, 1, 0, 5, 2, 3, 4)[t % 7]
        before = state
        loss, state = predicted[y]
        if not atoms:
            assert state.logs == before.logs
        likelihood *= exp(-loss)
        products = [p * d[y] for p, d in zip(products, choices)]
        evidence = sum(p * w for p, w in zip(products, prior))
        assert abs(log(likelihood) - log(evidence)) < 2.e-12
    assert state.step == 256 and not state.allow
    with pytest.raises(ValueError):
        state.predict(BASE, ())


@pytest.mark.parametrize("policy", POLICIES)
def test_worst_misses_and_prefix_bound(policy):
    base, atoms = Distribution(1., ()), ((7, 1.),)
    state, regret = State(policy), []
    bound = log(4 if policy == "all" else 2)
    for t in range(256):
        allowed = policy in ("all", "prior") or t < 41
        assert state.allow is allowed
        if not allowed:
            with pytest.raises(ValueError):
                state.predict(base, atoms)
        f = state.predict(base, atoms if allowed else ())
        loss, after = f.observe(8, 1000.)
        if not allowed:
            assert f.rate == 0. and loss == 1000. and after.logs == state.logs
        regret.append(loss - 1000.)
        assert fsum(regret) <= bound + 1.e-10
        state = after
    if policy in ("guard", "plain", "prefix"):
        assert .69 < fsum(regret) < log(2)


def test_empty_does_not_spend_budget_or_conflate_with_miss():
    s = State("guard")
    for t in range(66):
        assert s.allow == (t < 51)
        atoms = HIST if 10 <= t < 51 else ()
        f = s.predict(BASE, atoms)
        loss, new = f.observe(5, 2.)
        if not atoms:
            assert loss == BASE.loss(5, 2.) and s.logs == new.logs and f.rate == 0.
        else:
            assert loss > BASE.loss(5, 2.) and s.logs != new.logs
        s = new
    # A sparse hit keeps trust when the entire native term is negligible,
    # even though the histogram itself misses.
    f = State("guard").predict(BASE, HIST)
    loss, new = f.observe(0, 1000.)
    assert loss == pytest.approx(-log(.1875), abs=1.e-14)
    assert new.predict(BASE, HIST).rate == pytest.approx(f.rate, abs=1.e-14)


def test_plain_matches_original_until_stop():
    old, plain = Earlier(), State("plain")
    while plain.allow:
        i = plain.step
        y, nll = (1, .3) if i < 3 else (5, 1000.)
        atoms = () if i == 1 else HIST
        current = old.predict(BASE, atoms)
        expected, _, old = current.observe(y, nll)
        f = plain.predict(BASE, atoms)
        assert abs(f.rate - exp(current.log_value)) < 1.e-15
        got, plain = f.observe(y, nll)
        assert got == expected and old.logs == plain.logs
    assert plain.step < 256


def test_extreme_hit_and_overlapping_full_capacity():
    # The largest legal sparse and passage supports may total 524 IDs.
    base = Distribution(.25, tuple((i + 512, 1/16) for i in range(12)))
    atoms = tuple((i, 1/512) for i in range(512))
    f = State("guard").predict(base, atoms)
    loss, s = f.observe(0, 1000.)
    assert loss == pytest.approx(-log(.25 * f.rate / 512), abs=1.e-14)
    assert all(map(isfinite, s.logs)) and s.allow
    # In contrast, simultaneous proposals for an ID add both masses.
    f = State("guard").predict(BASE, HIST)
    loss, _ = f.observe(1, 1000.)
    assert loss == pytest.approx(-log(.0625 + .625 * f.rate * .25), abs=1.e-14)


def test_validation_and_immutability():
    assert set(POLICIES) == {"guard", "plain", "prefix", "all", "prior"}
    assert RATES == (0., 1/128, 1/32, 1/8)
    for bad in ("?", 1, False, None):
        with pytest.raises(ValueError):
            State(bad)
    for kw in (dict(step=True), dict(step=257), dict(logs=(0.,) * 3),
               dict(logs=(0., 0., 0., -1.)), dict(step=1, logs=(0., 0., 0., float("nan")))):
        with pytest.raises(ValueError):
            State("guard", **kw)
    s = State("guard")
    for malformed in (None, [], ([1, 1.],), ((1, .5), (1, .5)), ((3, .5), (2, .5)),
                      ((True, 1.),), ((-1, 1.),), ((248070, 1.),), ((1, float("nan")),),
                      ((1, .1),), ((1, 0.), (2, 1.)), tuple((i, 1/513) for i in range(513))):
        with pytest.raises(ValueError):
            s.predict(BASE, malformed)
    with pytest.raises(ValueError):
        s.predict(None, HIST)
    f = s.predict(BASE, HIST)
    with pytest.raises(FrozenInstanceError):
        s.step = 4
    with pytest.raises(FrozenInstanceError):
        f.base = None
    for y, nll in ((-1, 1.), (248070, 1.), (1, -1.), (1, float("inf"))):
        with pytest.raises(ValueError):
            f.observe(y, nll)
