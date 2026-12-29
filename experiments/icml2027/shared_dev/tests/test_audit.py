import math
from copy import deepcopy
import numpy as np
import pytest
import torch

from chain_dev import mix
from content_reader import panel
from evaluation import development as dev, linked
from shared_dev import audit as a, summary as s, protocol as p


def entry(exact=0, nll=2.0):
    return dict(first=exact, exact=exact, first_nll=nll, masked_nll=nll, causal_nll=nll)


def result(old=0, new=1):
    return dict(
        tokens=4, native=entry(old), mixed=entry(new), addressed=1, use_both=1, changed_companion=0
    )


@pytest.mark.parametrize(
    "bits",
    [
        dict(tokens=True),
        dict(addressed=2),
        dict(use_both=-1),
        dict(native=dict(entry(), exact=0.0)),
        dict(extra=1),
        dict(mixed=entry(nll=float("inf"))),
        dict(mixed=dict(entry(), causal_nll=0.0)),
    ],
)
def test_schema(bits):
    a.validate(result(), 4, False)
    with pytest.raises(ValueError):
        a.validate(dict(result(), **bits), 4, False)


def test_stale_when_supplied():
    x = result()
    for k in ("native", "mixed"):
        x[k]["stale"] = 0
    a.validate(x, 4, True)
    with pytest.raises(ValueError):
        a.validate(x, 4, False)
    x["mixed"]["stale"] = 1
    with pytest.raises(ValueError):
        a.validate(x, 4, True)


@pytest.mark.parametrize("diff", [0.0, 0.000027, 0.00083, 0.002])
def test_precision_reports_fp32_without_changing_values(diff):
    # All the address mass goes to a wrong token. Neural probability is exactly halved.
    z = result()
    val = 2 + math.log(2) + diff
    z["mixed"] = entry(0, val)
    mass = mix.Mass(
        torch.zeros(1, 32, dtype=torch.long), torch.ones(1, 4, 32, dtype=torch.float64) / 32
    )
    y = np.ones(4, dtype=np.int64)
    prior = deepcopy(z)
    if diff >= 0.001:
        with pytest.raises(ValueError):
            a.numerical(z, mass, y)
    else:
        m = a.numerical(z, mass, y)
        assert m["first_reconstruction_error"] == pytest.approx(diff)
        assert m["exceeds_initial_guard"] == int(diff > 1e-5)
        assert z == prior


def test_roundoff_with_matching_source():
    z = result()
    mass = mix.Mass(
        torch.zeros(1, 32, dtype=torch.long), torch.ones(1, 4, 32, dtype=torch.float64) / 32
    )
    y = np.zeros(4, dtype=np.int64)
    z["mixed"] = entry(1, -math.log(0.5 + 0.5 * math.exp(-2)))
    assert a.numerical(z, mass, y)["first_reconstruction_error"] < 1e-12
    z["mixed"]["masked_nll"] = 2.01
    with pytest.raises(ValueError):
        a.numerical(z, mass, y)


@pytest.mark.parametrize("x", [[1, True], [1, 2, 3], [2, 1], (1, 2)])
def test_pair_length_and_type(x):
    a.check_pair([1, 2], [1, 2])
    with pytest.raises(ValueError):
        a.check_pair(x, [1, 2])


def test_choices_are_prefix_only():
    x = np.random.default_rng(0).integers(0, 200, 1024, dtype=np.int64)
    for route in p.ROUTES:
        copy = x.copy()
        copy[960:] = copy[960:] + 1
        v = a.choice(mix.ConditionalIndex(), x, route, 0, 960)
        u = a.choice(mix.ConditionalIndex(), copy, route, 0, 960)
        assert u[1:] == v[1:] and all(np.array_equal(l, r) for l, r in zip(v[0], u[0]))
        assert max(v[1]) < 59
        with pytest.raises(ValueError):
            a.choice(mix.ConditionalIndex(), x, route, 32, 960)


def record():
    return dict(
        address_supported=0,
        changed_companion=0,
        correct_top=0,
        wrong_top=0,
        delta=0.0,
        miss_penalty=0.0,
        supported_delta=0.0,
        mass=0.0,
        gold_mass=0.0,
        touched=0,
        use_both=0,
        fingerprint="checked",
        suffix="suffix",
        pairs=[],
        work={},
        native_active=32.0,
        inactive_nll=224.0,
        native_nll=256.0,
        mixed_nll=256.0,
    )


@pytest.mark.parametrize(
    "fault",
    [
        dict(wrong_top=33),
        dict(gold_mass=1.0),
        dict(mass=-1.0),
        dict(native_active=300.0),
        dict(miss_penalty=-1.0),
        dict(mixed_nll=0.0),
        dict(delta=math.nan),
    ],
)
def test_decomposition(fault):
    a.text_fields(record())
    with pytest.raises(ValueError):
        a.text_fields(dict(record(), **fault))


def test_paired_denominator_and_interaction():
    q = s.weights(2, 2)
    assert (q.reshape(len(q), 2, 2).sum(-1) == 2).all()
    assert np.array_equal(q, s.weights(2, 2))
    values = np.array([[1, 2, 12, 8], [2, 1, 3, 5], [4, 4, 4, 4], [1, 1, 1, 1]])
    estimate = s.estimate(values, [1, 1, 4, 4], q)
    assert estimate["cells"]["lexical_neural"]["estimate"] == 0.8
    assert estimate["contrasts"]["interaction"]["estimate"] == pytest.approx(-0.2)
    for bad in ([1, 2, 3], [1, 0, 2, 3], [1, np.inf, 2, 3]):
        with pytest.raises(ValueError):
            s.estimate(values, bad, q)
    # The repeated protected improvement has zero sampling uncertainty here.
    x = np.tile(np.array([[1, 2, 1, 2]]), (4, 1))
    assert s.estimate(x, [1] * 4, q)["contrasts"]["interaction"]["ci95"] == [0.0, 0.0]


def mock_generation():
    def item(x=1):
        return dict(
            **result(0, x),
            precision={
                "first_reconstruction_error": 0.0,
                "global_excess": 0.0,
                "answer_mean_bound_residual": 0.0,
                "exceeds_initial_guard": 0,
            },
        )

    return dict(
        linked=[
            dict(domain=d, task=t, answers=[item() for _ in range(16)])
            for d in linked.LANGUAGES
            for t in linked.TASKS
            for _ in range(4)
        ],
        single=[
            dict(
                identity={"domain": d, "i": i},
                scores={name: item(int(name != "removed")) for name in panel.CONDITIONS},
            )
            for d in linked.LANGUAGES
            for i in range(20)
        ],
    )


def test_coverage_and_net():
    v = mock_generation()
    u = deepcopy(v)
    scores = s.generation(v, u)
    assert scores["linked"]["overall"]["queries"] == 512
    assert scores["linked"]["first_query"]["queries"] == 32
    assert (
        scores["single"]["net"]["metrics"]["net_exact"]["cells"]["protected_copy"]["estimate"]
        == 1.0
    )
    assert scores["diagnostics"]["native"]["queries"] == 752
    u["single"][0]["identity"]["i"] = 5
    with pytest.raises(ValueError, match="mismatched"):
        s.generation(v, u)


def test_text_context_order_and_inactive():
    a0 = {
        str(n): [
            {k: v for k, v in record().items() if k not in ("pairs", "work")} for _ in range(256)
        ]
        for n in p.SIZES
    }
    a1 = deepcopy(a0)
    for item in a1["4096"]:
        item.update(native_nll=480.0, mixed_nll=480.0, inactive_nll=448.0)
    z = s.natural(a0, a1)
    assert z["short_minus_full"]["cells"]["protected_neural"]["estimate"] == 224 / 256
    assert z["4096"]["inactive"]["contrasts"]["route_neural"]["estimate"] == 1.0
    assert z["4096"]["active"]["contrasts"]["route_neural"]["estimate"] == 0.0
    a1["16384"][0]["suffix"] = "wrong"
    with pytest.raises(ValueError, match="suffix"):
        s.natural(a0, a1)


def test_incomplete_packet():
    with pytest.raises(ValueError):
        p.key("unknown", ())
    assert dev._digest(np.zeros((2, 5), dtype=np.uint32)) == dev._digest(
        np.zeros(10, dtype=np.int64)
    )


def test_cannot_gain_without_support():
    r = result()
    r["mixed"] = dict(entry(1, 1.5), first_nll=2 + math.log(2))
    mass = mix.Mass(
        torch.zeros(1, 32, dtype=torch.long), torch.ones(1, 4, 32, dtype=torch.float64) / 32
    )
    with pytest.raises(ValueError, match="residual"):
        a.numerical(r, mass, np.ones(4, dtype=np.int64))


def test_bounds_with_known_losses():
    g = torch.Generator().manual_seed(27)
    for n in [2, 3, 4, 32]:
        for _ in range(25):
            total = torch.rand((n,), generator=g, dtype=torch.double)
            matched = total * torch.rand((n,), generator=g, dtype=torch.double)
            matched[0] = 0.0
            x = 100 * torch.rand((n,), generator=g, dtype=torch.double)
            delta = -torch.logaddexp(torch.log1p(-total / 2), torch.log(matched / 2) + x)
            assert a.group_error(total, matched, float(x.sum()), float(delta.sum())) < 1e-10


def test_identical_domain_draws():
    w = s.weights(4, 64)
    d = np.random.default_rng(199).normal(size=(4, 64))
    ids = np.random.default_rng(s.language.SEED).integers(0, 64, size=(4, s.language.DRAWS, 64))
    for j in range(4):
        z = np.stack([np.zeros(64), d[j], np.zeros(64), d[j]], axis=-1)
        out = s.estimate(z, [1] * 64, w[:, 64 * j : 64 * (j + 1)])
        interval = s.language.interval(d[j : j + 1], ids[j : j + 1])
        assert out["contrasts"]["copy_lexical"]["ci95"] == pytest.approx(interval["interval95"])


def test_linked_and_single_subgroups_use_columns_from_the_same_draws(monkeypatch):
    real = s.answer_group
    seen = []

    def capture(groups, **kw):
        seen.append(kw["draws"].copy())
        return real(groups, **kw)

    monkeypatch.setattr(s, "answer_group", capture)
    cases = mock_generation()
    s.panels(cases, cases)
    linked_draws = s.weights(8, 4)
    singles = s.weights(2, 20)
    assert np.array_equal(seen[0], seen[1]) and np.array_equal(seen[0], linked_draws)
    for i in range(4):
        assert np.array_equal(
            seen[2 + i],
            np.concatenate(
                [linked_draws[:, i * 4 : i * 4 + 4], linked_draws[:, 16 + i * 4 : 20 + i * 4]],
                axis=1,
            ),
        )
    assert np.array_equal(seen[6], linked_draws[:, :16])
    assert np.array_equal(seen[7], linked_draws[:, 16:])
    for w in seen[8:-2]:
        assert np.array_equal(w, singles)
    assert np.array_equal(seen[-2], singles[:, :20])
    assert np.array_equal(seen[-1], singles[:, 20:])
    with pytest.raises(ValueError, match="resampling"):
        real([[[(result(), result())]]], draws=np.zeros((10000, 1)))
