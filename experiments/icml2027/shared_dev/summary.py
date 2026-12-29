"""Paired contrasts with the same resampling indices for every arm."""

import numpy as np

from chain_dev import language, report
from content_reader import panel
from data import check
from evaluation import linked

from . import protocol as p

CELLS = ("lexical_neural", "lexical_copy", "protected_neural", "protected_copy")
EFFECTS = {
    "route_neural": (-1, 0, 1, 0),
    "copy_lexical": (-1, 1, 0, 0),
    "copy_protected": (0, 0, -1, 1),
    "route_copy": (0, -1, 0, 1),
    "protected_copy_minus_lexical_neural": (-1, 0, 0, 1),
    "interaction": (1, -1, -1, 1),
}


def weights(groups, count):
    """Paired multinomial multiplicities within equal-size document strata."""
    check(type(groups) is int and type(count) is int and groups > 0 and count > 0, "invalid strata")
    r = np.random.default_rng(language.SEED)
    draws = r.integers(0, count, size=(groups, language.DRAWS, count))
    indices = draws + np.arange(groups)[:, None, None] * count
    ids = indices.transpose(1, 0, 2).reshape(language.DRAWS, -1)
    flat = ids + np.arange(language.DRAWS)[:, None] * (groups * count)
    result = np.bincount(flat.ravel(), minlength=flat.size).reshape(ids.shape)
    check(
        (result.reshape(language.DRAWS, groups, count).sum(-1) == count).all(),
        "unbalanced resampling",
    )
    return result.astype(np.float64)


def estimate(values, denominators, w):
    """Aggregate each contrast before taking percentiles, with shared token denominators."""
    z = np.asarray(values, dtype=np.float64)
    counts = np.asarray(denominators, dtype=np.float64)
    check(
        z.ndim == 2
        and z.shape == (len(counts), 4)
        and counts.ndim == 1
        and w.shape == (language.DRAWS, len(counts))
        and np.isfinite(z).all()
        and np.isfinite(counts).all()
        and (counts > 0).all(),
        "invalid paired contrast",
    )
    avg = z.sum(0) / counts.sum()
    sample = (w @ z) / (w @ counts)[:, None]
    check(np.isfinite(sample).all(), "empty draw")

    def interval(c):
        coef = np.asarray(c, dtype=np.float64)
        return dict(
            estimate=float(avg @ coef), ci95=np.quantile(sample @ coef, [0.025, 0.975]).tolist()
        )

    return dict(
        cells={k: interval(c) for k, c in zip(CELLS, np.eye(4), strict=True)},
        contrasts={k: interval(c) for k, c in EFFECTS.items()},
    )


def answer_group(strata, *, net=False, draws=None):
    check(len({len(items) for items in strata}) == 1 and all(strata), "unequal strata")
    docs = [doc for items in strata for doc in items]
    w = weights(len(strata), len(strata[0])) if draws is None else draws
    check(
        w.shape == (language.DRAWS, len(docs))
        and np.isfinite(w).all()
        and (w >= 0).all()
        and (w == np.floor(w)).all()
        and (w.reshape(language.DRAWS, len(strata), -1).sum(-1) == len(strata[0])).all(),
        "invalid document resampling",
    )
    out = {}
    for field in ("net_exact",) if net else ("exact", "first", "causal_nll"):
        token = field == "causal_nll"
        num = []
        den = []
        for doc in docs:
            counts = [q[0]["tokens"] if token else 1 for q in doc]
            check(
                all({e["tokens"] for e in q} == {q[0]["tokens"]} for q in doc),
                "mismatched answer lengths",
            )

            def measure(q, j, key):
                if net:
                    return q[j][key]["exact"] - q[j + 2][key]["exact"]
                return q[j][key][field]

            num.append(
                [
                    sum(n * measure(q, j, mode) for n, q in zip(counts, doc, strict=True))
                    for j in range(2)
                    for mode in ("native", "mixed")
                ]
            )
            den.append(sum(counts))
        out[field] = estimate(num, den, w)
    return dict(documents=len(docs), queries=sum(map(len, docs)), metrics=out)


def panels(native, protected):
    groups = {(l, t): [] for l in linked.LANGUAGES for t in linked.TASKS}
    for a, b in zip(native["linked"], protected["linked"], strict=True):
        check(
            {k: v for k, v in a.items() if k != "answers"}
            == {k: v for k, v in b.items() if k != "answers"},
            "nonpaired document",
        )
        groups[(a["domain"], a["task"])].append(list(zip(a["answers"], b["answers"], strict=True)))
    check(
        len(groups) == 8
        and all(len(g) == 4 and all(len(d) == 16 for d in g) for g in groups.values()),
        "linked counts",
    )
    both = [*groups.values()]
    full_weights = weights(len(both), 4)
    blocks = full_weights.reshape(language.DRAWS, len(both), 4)

    def subset(keys):
        indices = [j for j, key in enumerate(groups) if key in keys]
        part = blocks[:, indices, :].reshape(language.DRAWS, -1)
        return answer_group([both[j] for j in indices], draws=part)

    link = dict(
        overall=answer_group(both, draws=full_weights),
        first_query=answer_group([[[d[0]] for d in g] for g in both], draws=full_weights),
        tasks={t: subset({(l, t) for l in linked.LANGUAGES}) for t in linked.TASKS},
        domains={l: subset({(l, t) for t in linked.TASKS}) for l in linked.LANGUAGES},
    )
    trials = {lang: [] for lang in linked.LANGUAGES}
    for a, b in zip(native["single"], protected["single"], strict=True):
        check(a["identity"] == b["identity"], "mismatched single-key trial")
        trials[a["identity"]["domain"]].append((a["scores"], b["scores"]))
    check(all(len(g) == 20 for g in trials.values()), "single-key counts")

    def strata(names):
        return [[[tuple(q[k] for k in names for q in pair)] for pair in g] for g in trials.values()]

    single_weights = weights(len(trials), 20)
    single = {name: answer_group(strata([name]), draws=single_weights) for name in panel.CONDITIONS}
    net = strata(["original", "removed"])
    single["net"] = answer_group(net, net=True, draws=single_weights)
    single["net_by_language"] = {
        name: answer_group([g], net=True, draws=single_weights[:, 20 * i : 20 * (i + 1)])
        for i, (name, g) in enumerate(zip(trials, net, strict=True))
    }
    return link, single


def generation(native, protected):
    link, single = panels(native, protected)
    diagnostics = {}
    for name, raw in zip(p.ROUTES, (native, protected), strict=True):
        entries = [r for d in raw["linked"] for r in d["answers"]]
        entries += [q for d in raw["single"] for q in d["scores"].values()]
        checks = [r["precision"] for r in entries]
        diagnostics[name] = dict(
            queries=len(entries),
            changed_companion=sum(r["changed_companion"] for r in entries),
            exceeds_initial_guard=sum(z["exceeds_initial_guard"] for z in checks),
            maxima={
                k: max(z[k] for z in checks)
                for k in (
                    "first_reconstruction_error",
                    "global_excess",
                    "answer_mean_bound_residual",
                )
            },
            linked=report.numbers(entries[:512]),
            single={
                k: report.numbers([v["scores"][k] for v in raw["single"]]) for k in panel.CONDITIONS
            },
        )
    return dict(linked=link, single=single, diagnostics=diagnostics)


def natural(native, protected):
    rows = {}
    w = weights(4, 64)
    result = {}
    for n in p.SIZES:
        part = []
        for i, (a, b) in enumerate(zip(native[str(n)], protected[str(n)], strict=True)):
            check(
                a["fingerprint"] == b["fingerprint"]
                and a["suffix"] == b["suffix"] == native["4096"][i]["suffix"],
                "natural document or suffix changed",
            )
            part.append((a, b))
        check(len(part) == 256, "natural count")
        values = np.array(
            [[q[k] for q in pair for k in ("native_nll", "mixed_nll")] for pair in part]
        )
        idle = np.array([[q["inactive_nll"] for q in pair for _ in range(2)] for pair in part])
        rows[n] = values
        result[str(n)] = dict(
            documents=256,
            tokens=65536,
            full=estimate(values, [256] * 256, w),
            inactive=estimate(idle, [224] * 256, w),
            active=estimate(values - idle, [32] * 256, w),
            changed_companion=sum(q[1]["changed_companion"] for q in part),
            domains={
                topic: estimate(
                    values[i * 64 : (i + 1) * 64], [256] * 64, w[:, i * 64 : (i + 1) * 64]
                )
                for i, topic in enumerate(language.DOMAINS)
            },
        )
    result["short_minus_full"] = estimate(rows[4096] - rows[16384], [256] * 256, w)
    for route, text in zip(p.ROUTES, (native, protected), strict=True):
        result[route + "_copy_effects"] = language.summarize(text)
    return result
