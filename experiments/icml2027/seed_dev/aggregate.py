"""Paired descriptive intervals, resampling whole documents inside fixed strata."""

from collections import defaultdict
import math

import numpy as np

from analysis_dev.linked_delta import linked_effects
from data import check
from evaluation import development as dev, linked
from evaluation.long_context import digest
from .protocol import SPAN, WORLD

DRAWS = 10000
SEED = 42
PROBE_METRICS = (
    "nll",
    "first",
    "exact",
    "removed",
    "latest",
    "stale",
    "unrelated",
    "net",
    "hit",
    "region_hit",
    "shortlist_hit",
    "candidate_hit",
)


def _interval(values, unit):
    """Values have shape [strata, documents per stratum, numerator and denominator]."""
    x = np.asarray(values, dtype=np.float64)
    groups, count, width = x.shape
    check(
        width == 2 and count >= 2 and np.isfinite(x).all() and (x[..., 1] > 0).all(),
        "invalid document totals",
    )
    ids = np.random.default_rng(SEED).integers(count, size=(groups, DRAWS, count))
    sample = x[np.arange(groups)[:, None, None], ids].sum((0, 2))
    return dict(
        estimate=float(x[..., 0].sum() / x[..., 1].sum()),
        ci95=np.quantile(sample[:, 0] / sample[:, 1], [0.025, 0.975]).tolist(),
        unit=unit,
    )


def _linked(a, b):
    # Aligned minus historical. Reuse the campaign's frozen 8 x 4 document estimator.
    newer, prior = a["records"], b["records"]
    effect = linked_effects(newer, prior, draws=DRAWS, seed=SEED)
    strata = defaultdict(list)
    for x, y in zip(newer, prior, strict=True):
        pairs = list(zip(x["answers"], y["answers"], strict=True))
        check(
            all(
                {k: v for k, v in p.items() if k != "learned"}
                == {k: v for k, v in q.items() if k != "learned"}
                for p, q in pairs
            ),
            "changed linked coverage",
        )
        strata[x["domain"], x["task"]].append(pairs)
    for k in ("masked_nll", "first", "stale"):
        rows = []
        for key in sorted(strata):
            if k == "stale" and key[1] != "update":
                continue
            group = []
            for doc in strata[key]:
                numerator, denominator = 0.0, 0
                for x, y in doc:
                    w = x["tokens"] if k == "masked_nll" else 1
                    numerator += (x["learned"][k] - y["learned"][k]) * w
                    denominator += w
                group.append((numerator, denominator))
            rows.append(group)
        effect["learned_" + ("stale_rate" if k == "stale" else k)] = _interval(
            rows, "tokens" if k == "masked_nll" else "answers"
        )
    for k, stats in effect.items():
        if k == "page_recall":
            check(stats["estimate"] == 0, "changed selected pages")
        else:
            field = k.removeprefix("learned_")
            delta = a["overall"]["learned"][field] - b["overall"]["learned"][field]
            check(
                math.isclose(stats["estimate"], delta, abs_tol=1e-10), "linked reduction mismatch"
            )

    def public(r):
        return dict(
            overall=r["overall"],
            tasks={k: r["tasks"][k]["learned"] for k in linked.TASKS},
            languages={k: r["languages"][k]["learned"] for k in linked.LANGUAGES},
        )

    return dict(legacy=public(b), aligned=public(a), aligned_minus_legacy=effect)


def _probe(a, b):
    def array(rows, field):
        def value(r):
            return r["exact"] - r["removed"] if field == "net" else r[field]

        return np.asarray([value(r) for r in rows], dtype=np.float64).reshape(2, 20)

    for x, y in zip(a, b, strict=True):
        check(
            x["span"] == y["span"] == SPAN
            and 0 < x["gap"] < SPAN
            and all(
                x[k] == y[k]
                for k in (
                    "source",
                    "domain",
                    "id",
                    "gap",
                    "region_hit",
                    "candidate_hit",
                    "shortlist_hit",
                    "hit",
                )
            )
            and all(
                t[k] in (0, 1) for t in (x, y) for k in PROBE_METRICS if k not in ("nll", "net")
            )
            and all(
                math.isfinite(t["nll"]) and t["nll"] >= 0 and math.isfinite(t["background"])
                for t in (x, y)
            ),
            "unpaired or invalid single-key score",
        )
    check(len({r["source"] for r in a}) == 40, "duplicated single-key source")
    out = dict(legacy={}, aligned={}, aligned_minus_legacy={})
    for field in PROBE_METRICS:
        x, y = array(a, field), array(b, field)
        for key, v in (("aligned", x), ("legacy", y)):
            out[key][field] = dict(
                overall=float(v.mean()),
                languages=dict(zip(linked.LANGUAGES, v.mean(1).tolist(), strict=True)),
            )
        # probe depth is j % 10. Pair both documents in each language/depth stratum.
        delta = (x - y).reshape(2, 2, 10).transpose(0, 2, 1).reshape(20, 2)
        out["aligned_minus_legacy"][field] = _interval(
            np.stack((delta, np.ones_like(delta)), axis=-1), "documents"
        )
    return out


def summarize(original, parts):
    check([p["rank"] for p in parts] == list(range(WORLD)), "wrong worker inventory")
    for p in parts:
        rank = p["rank"]
        expected = [
            [r for r in original["trials"] if r["id"] % WORLD == rank],
            original["linked"]["records"][rank::WORLD],
        ]
        check(p["replay"] == digest(expected), "legacy shard replay mismatch")
        check(
            len(p["records"]) == len(p["work"]) == 4
            and [(r["domain"], r["id"]) for r in p["records"]]
            == [(linked.LANGUAGES[d], j) for d, j, _ in linked._inventory()[rank::WORLD]]
            and [(r["domain"], r["id"]) for r in p["trials"]]
            == [(d, j) for d in linked.LANGUAGES for j in range(rank, 20, WORLD)],
            "misassigned worker rows",
        )
    trials = dev._ordered(parts, "trials", linked.LANGUAGES, 20)
    legacy = original["linked"]
    aligned = linked.linked_aggregate(
        [dict(legacy, rank=p["rank"], records=p["records"]) for p in parts]
    )
    account = [r for p in parts for r in p["work"]]
    check(
        all(
            w["queries"] == 16
            and 0 <= w["latent_changed"] <= 16
            and 0 < w["legacy_positions"] < SPAN
            and w["legacy_positions"] <= w["aligned_positions"] <= 16 * w["legacy_positions"]
            and math.isfinite(w["latent_max_abs"])
            and w["latent_max_abs"] >= 0
            for w in account
        ),
        "invalid prefill accounting",
    )
    work = {
        k: sum(x[k] for x in account)
        for k in ("queries", "legacy_positions", "aligned_positions", "latent_changed")
    }
    work.update(
        latent_max_abs=max(x["latent_max_abs"] for x in account),
        single_key_positions_per_condition=40 * 4 * (SPAN - 32),
        paired_routes=work["queries"] + len(trials) * 4,
    )
    return dict(
        legacy_exact_replay=True,
        bootstrap_draws=DRAWS,
        bootstrap_seed=SEED,
        prefill=work,
        linked=_linked(aligned, legacy),
        single_key=_probe(trials, original["trials"]),
    )
