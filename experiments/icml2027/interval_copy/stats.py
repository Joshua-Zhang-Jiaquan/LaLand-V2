"""Paired training diagnostics on complete reciprocal histories. No model selection."""

import numpy as np

import guard_stats as old
from reader_transfer_131.effects import weights
from suffix_cache.engine import check
from . import CAP

CONTROL = ("uncapped", "fixed", "guarded", "full_budget", "strict_budget")
TARGETS = 256
EPS = 1e-12


def worst(excess):
    """Max L(candidate) − L(buffer) over every interval, including an empty interval."""
    a = np.asarray(excess)
    check(
        a.dtype == np.float64 and np.isfinite(a).all() and a.shape[-1:] == (TARGETS,),
        "need all 256 finite losses",
    )
    sums = np.cumsum(a, axis=-1)
    minima = np.minimum.accumulate(np.minimum(sums, 0.0), axis=-1)
    return (sums - minima).max(axis=-1)


def _vector(values):
    check(values.shape == (36, 2) and np.isfinite(values).all(), "missing pair or recipient")
    return values.mean(axis=1)


def _summary(vector):
    check(vector.shape == (36,) and np.isfinite(vector).all(), "expected whole reciprocal pairs")
    return dict(
        mean=float(vector.mean()),
        ci95=np.quantile(weights() @ vector, [0.025, 0.975]).tolist(),
        positive=int((vector > EPS).sum()),
        negative=int((vector < -EPS).sum()),
        ties=int((np.abs(vector) <= EPS).sum()),
        by_domain=dict(en=float(vector[:3].mean()), math=float(vector[3:].mean())),
    )


def _risk(panel, record):
    before = record["buffer"]
    check(
        all(
            row.shape == (36, 2, 2, TARGETS)
            and row.dtype == np.float64
            and np.isfinite(row).all()
            and row.min() >= 0
            for row in record.values()
        ),
        "incomplete treatment or context",
    )
    check(
        np.array_equal(before[:, :, 0], before[:, :, 1]),
        "different buffered evidence after exchange",
    )
    proposal = record["capped"]
    excess = {k: v - before for k, v in record.items()}
    interval = {k: worst(x) for k, x in excess.items()}
    check(interval["capped"].max() <= CAP + 1e-9, "contiguous excess bound violated")
    effects = {}
    status = {}
    for k, v in record.items():
        diff = excess[k][:, :, 0].mean(axis=-1)
        harm = np.maximum(0.0, diff)
        bound = interval[k][:, :, 0]
        effects[k + ".loss"] = _vector(v[:, :, 0].mean(-1))
        effects[k + ".gain"] = _vector(-diff)
        effects[k + ".exchange"] = _vector((v[:, :, 1] - v[:, :, 0]).mean(-1))
        effects[k + ".worst"] = _vector(bound)
        effects[k + ".harm"] = _vector(harm)
        status[k] = dict(
            regressions=int((diff > EPS).sum()),
            improved=int((diff < -EPS).sum()),
            max_harm=float(harm.max()),
            max_interval=float(bound.max()),
            intervals_above_cap=int((bound > CAP + 1e-9).sum()),
            max_exchanged=float(interval[k][:, :, 1].max()),
        )
    for name in CONTROL:
        effects[name + ".over"] = _vector((record[name][:, :, 0] - proposal[:, :, 0]).mean(-1))
        effects[name + ".reduction"] = _vector(
            interval[name][:, :, 0] - interval["capped"][:, :, 0]
        )
        check(
            np.allclose(
                effects[name + ".over"],
                effects["capped.gain"] - effects[name + ".gain"],
                atol=1e-12,
                rtol=0,
            ),
            "broken difference identity",
        )
    for k, x in panel.items():
        check(x.shape == (36, 2, 2, TARGETS) and x.dtype == np.bool_, "missing decisions")
        for idx, v in enumerate(("intact", "exchanged")):
            count = x[:, :, idx].sum(axis=-1)
            effects[k + "." + v] = _vector(count)
            status[k + "." + v] = dict(
                total=int(count.sum()),
                recipients=int((count > 0).sum()),
                en=int(count[:3].sum()),
                math=int(count[3:].sum()),
            )
    check(not np.any(panel["hit"] & ~panel["active"]), "uninvited remote votes")
    return effects, status


def once(new, prior):
    values, original, child, strict, guarded = prior
    old._effects(*prior)
    b = np.broadcast_to(values[..., 1, 2, None, :], child.shape)
    check(np.max(np.abs(b - new["buffer"])) < 2e-10, "buffer disagrees with archived reader")
    records = {name: new[name] for name in ("capped", "uncapped", "fixed")}
    records.update(buffer=b, guarded=guarded)
    for label, other in (("full_budget", values[..., 2:4, 2, :]), ("strict_budget", child)):
        records[label] = old._causal(dict(buffer=(b, old.BETA), candidate=(other, old.R)))
    groups = {}
    for i, name in enumerate(("neural65", "neural131")):
        arms = {k: v[:, :, i] for k, v in records.items()}
        support = {k: new[k][:, :, i] for k in ("active", "hit")}
        groups[name] = _risk(support, arms)
    check(
        groups["neural65"][1]["active.intact"] == groups["neural131"][1]["active.intact"],
        "input dependence in eligibility",
    )
    return groups


def compare(earlier, primary):
    result = {}
    for name in ("neural65", "neural131"):
        left, ls = earlier[name]
        right, rs = primary[name]
        check(left.keys() == right.keys(), "mismatched treatment sets")
        result[name] = dict(
            earlier={k: _summary(x) for k, x in left.items()},
            primary={k: _summary(x) for k, x in right.items()},
            change={k: _summary(x - left[k]) for k, x in right.items()},
            earlier_counts=ls,
            primary_counts=rs,
        )
    reading = result["neural65"]["primary"]
    tests = {
        k: reading[k]["ci95"][0] > 0
        for k in (
            "capped.gain",
            "capped.exchange",
            "full_budget.reduction",
            "uncapped.over",
            "fixed.over",
        )
    }
    result["decision"] = dict(
        tests=tests, joint=all(list(tests.values())[:3]), clipping_advantage=all(tests.values())
    )
    return result
