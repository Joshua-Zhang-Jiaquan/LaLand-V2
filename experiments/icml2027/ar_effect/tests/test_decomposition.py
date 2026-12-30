"""Fabricated sums with known affine effects for direct whole-document resampling."""

import json

import numpy as np
import pytest

from ar_effect import decomposition as d


DOMAINS = ("english", "chinese", "math", "qa")


def _inputs():
    rows, reference = [], []
    for i in range(256):
        a = dict(domain=DOMAINS[i // 64], index=i % 64)
        b = a.copy()
        x = i / 256
        for length, k in (("4096", 1), ("16384", 0)):
            loss = (3.5 + 2 * x, 4.5 + 2 * x + k / 4, 4 + 2 * x + k / 4, 4 + x + k / 4 + k * x)
            first = (1 + x, 1 + x, 1 + x, 2 + 2 * x + k / 2)
            a[length] = dict(
                loss={arm: 256 * v for arm, v in zip(d.s.ARMS, loss, strict=True)},
                first={arm: 8 * v for arm, v in zip(d.s.ARMS, first, strict=True)},
                rms={name: 1.0 for name in d.s.RMS},
            )
            b[length] = dict(loss=256 * (3 + x), first=8 * (2 + x + k))
        rows.append(a)
        reference.append(b)
    return rows, reference


def _expected(x, k):
    zero = np.zeros_like(x)
    return dict(
        loss=dict(
            s29=3 + x,
            two_minus_s29=1 + k / 4 + k * x,
            two_minus_one=(k - 1) * x,
            one_minus_project=zero - 0.5,
            project_minus_bypass=zero + 1 + k / 4,
            bypass_minus_s29=0.5 + x,
        ),
        first=dict(
            s29=2 + x + k,
            two_minus_s29=x - k / 2,
            two_minus_one=1 + x + k / 2,
            one_minus_project=zero,
            project_minus_bypass=zero,
            bypass_minus_s29=zero - 1 - k,
        ),
    )


def test_all_terms_and_paired_context_intervals():
    report = d.analyze(*_inputs())
    json.dumps(report, allow_nan=False)
    assert report["seed"] == 20261230 and report["draws"] == 10000
    rng = np.random.default_rng(20261230)
    draws = {}
    for i, domain in enumerate(DOMAINS):
        x = (np.arange(64) + i * 64) / 256
        picks = rng.integers(64, size=(10000, 64))
        draws[domain] = np.r_[x.mean(), x[picks].mean(axis=1)]
    draws[None] = np.mean(list(draws.values()), axis=0)
    for domain, x in draws.items():
        short, full = _expected(x, 1), _expected(x, 0)
        for name in ("4096", "16384", "short_minus_full"):
            panel = report[name] if name == "short_minus_full" else report["lengths"][name]
            group = panel["overall"] if domain is None else panel["domains"][domain]
            assert group["documents"] == (256 if domain is None else 64)
            assert group["tokens"] == group["documents"] * 256
            for metric in ("loss", "first"):
                assert group[metric].keys() == short[metric].keys()
                for term, a in short[metric].items():
                    b = full[metric][term]
                    expected = {"4096": a, "16384": b, "short_minus_full": a - b}[name]
                    value = group[metric][term]
                    assert value["estimate"] == expected[0]
                    np.testing.assert_allclose(
                        value["ci95"], np.percentile(expected[1:], [2.5, 97.5]), atol=1e-13, rtol=0
                    )


@pytest.mark.parametrize(
    "mutate",
    [
        lambda a, b: a.pop(),
        lambda a, b: b.pop(),
        lambda a, b: b.reverse(),
        lambda a, b: b[0].update(index=False),
        lambda a, b: a[128].update(domain="english"),
        lambda a, b: a[0]["4096"]["rms"].clear(),
        lambda a, b: b[0]["16384"].update(first=1e6),
        lambda a, b: b[0]["4096"].update(loss=float("nan")),
        lambda a, b: b[0]["4096"].update(first=True),
        lambda a, b: b[0]["4096"].update(extra=0.0),
    ],
)
def test_reject_unpaired_or_corrupt_sums(mutate):
    rows, reference = _inputs()
    mutate(rows, reference)
    with pytest.raises(ValueError):
        d.analyze(rows, reference)


def test_per_document_identity_precedes_sampling(monkeypatch):
    real = d._cell

    def broken(cell, reference):
        result = real(cell, reference)
        result[0, 3] += 0.01
        return result

    monkeypatch.setattr(d, "_cell", broken)
    monkeypatch.setattr(d.s, "_samples", lambda _: pytest.fail("resampled corrupt documents"))
    with pytest.raises(ValueError, match="decomposition mismatch"):
        d.analyze(*_inputs())


def test_check_every_draw_even_if_domain_errors_cancel(monkeypatch):
    real = d.s._samples

    def broken(data):
        result = real(data)
        # Corrupt only the last context-change draw for the first-slot residual.
        result[2, -1, 2, 1, -1] += 1
        result[3, -1, 2, 1, -1] -= 1
        return result

    monkeypatch.setattr(d.s, "_samples", broken)
    with pytest.raises(ValueError, match="decomposition mismatch"):
        d.analyze(*_inputs())
