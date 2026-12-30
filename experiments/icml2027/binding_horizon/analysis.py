"""Paired aggregate estimates for the fixed linked and single-key development panels."""

import math

import numpy as np

_LANGUAGES = ("english", "chinese")
_TASKS = ("span", "related", "math", "update")
_CONDITIONS = ("original", "removed", "latest", "unrelated", "source_shift", "query_earlier")
_DEPTHS = ("far", "recent")
_ARMS = ("FF", "RF", "FR", "RR")
_PAIRS = ((1, 0), (2, 0), (3, 0), (3, 1), (3, 2))
_DRAWS = 10000
_SEED = 20261230
_VISIBLE = 4064


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _fields(obj, keys):
    _check(type(obj) is dict and set(obj) == set(keys), "unexpected measurement fields")


def _answer(item, label):
    _fields(item, ("tokens", "distances", "arms"))
    tokens, distances, arms = item["tokens"], item["distances"], item["arms"]
    required = 2 if label in ("math", "related") else int(label != "removed")
    _check(
        type(tokens) is int and (tokens == 4 or (label == "math" and tokens == 3)),
        "invalid answer length",
    )
    _check(
        type(distances) is list
        and len(distances) == required
        and all(type(d) is int and 0 < d <= 16352 for d in distances)
        and len(set(distances)) == required
        and (label not in _TASKS or min(distances) > 4096),
        "invalid evidence distances",
    )
    _fields(arms, _ARMS)
    flags = ("exact", "first", "stale") if label in ("update", "latest") else ("exact", "first")
    far = sum(d > _VISIBLE for d in distances)
    for name, row in arms.items():
        _fields(row, (*flags, "causal_nll", "selected", "far_slots"))
        _check(
            all(type(row[k]) is int and row[k] in (0, 1) for k in flags)
            and row["exact"] + row.get("stale", 0) <= 1,
            "invalid answer flag",
        )
        nll = row["causal_nll"]
        _check(type(nll) is float and math.isfinite(nll) and nll >= 0, "invalid causal loss")
        hit, slots = row["selected"], row["far_slots"]
        _check(
            type(slots) is int
            and 0 <= slots <= 2
            and (name[1] == "F" or slots == 0)
            and type(hit) is int
            and 0 <= hit <= min(slots, far) + min(2 - slots, required - far),
            "inconsistent evidence selection",
        )
    for left, right in (("FF", "RF"), ("FR", "RR")):
        _check(
            all(arms[left][k] == arms[right][k] for k in ("selected", "far_slots")),
            "state intervention changed the search",
        )


def _inventory(records):
    _check(type(records) is list and len(records) == 72, "incomplete development panel")
    seen = set()
    for i, doc in enumerate(records):
        _fields(doc, ("kind", "language", "task", "id", "answers"))
        linked = i < 32
        kind, language, task, ident = (doc[k] for k in ("kind", "language", "task", "id"))
        _check(
            kind == ("linked" if linked else "single")
            and language in _LANGUAGES
            and (task in _TASKS if linked else task == "single")
            and type(ident) is int
            and ident >= 0
            and (kind, language, ident) not in seen,
            "invalid or repeated document",
        )
        seen.add((kind, language, ident))
        labels = (task,) * 16 if linked else _CONDITIONS
        answers = doc["answers"]
        _check(type(answers) is list and len(answers) == len(labels), "wrong question count")
        for item, label in zip(answers, labels, strict=True):
            _answer(item, label)
    _check(
        sum(a["tokens"] for d in records[:32] for a in d["answers"]) == 1999,
        "unexpected linked token inventory",
    )


def _stratum(doc):
    if doc["kind"] == "linked":
        return doc["task"]
    # Keep all layouts, including the removal, at the original source's depth.
    return "far" if doc["answers"][0]["distances"][0] > _VISIBLE else "recent"


def _multiplicities(docs, linked):
    """The first row is the original panel. Later rows reuse whole-document draws."""
    rng = np.random.Generator(np.random.PCG64(_SEED))
    draws = rng.integers(0, 4, size=(_DRAWS, 8, 4)) if linked else None
    weights = np.ones((_DRAWS + 1, len(docs)), dtype=np.int32)
    strata = _TASKS if linked else _DEPTHS
    for language_index, language in enumerate(_LANGUAGES):
        members = [i for i, d in enumerate(docs) if d["language"] == language]
        _check(len(members) == (16 if linked else 20), "language imbalance")
        for j, label in enumerate(strata):
            ids = [i for i in members if _stratum(docs[i]) == label]
            n = len(ids)
            _check(n == 4 if linked else n > 0, "missing or imbalanced stratum")
            sample = (
                draws[:, 4 * language_index + j] if linked else rng.integers(0, n, size=(_DRAWS, n))
            )
            bins = sample + n * np.arange(_DRAWS)[:, None]
            weights[1:, ids] = np.bincount(bins.ravel(), minlength=_DRAWS * n).reshape(_DRAWS, n)
    return weights


def _metric(groups, weights, name, net):
    """Pool answer numerators and their token or question counts on every draw."""
    loss = name == "causal_nll"
    totals = np.zeros((len(groups), 5), dtype=np.float64)
    outcomes = []
    for i, group in enumerate(groups):
        for answer in group[:1] if net else group:
            if name not in answer["arms"]["FF"]:
                continue
            scale = answer["tokens"] if loss else 1
            row = [answer["arms"][arm][name] for arm in _ARMS]
            if net:
                row = [row[k] - group[1]["arms"][arm][name] for k, arm in enumerate(_ARMS)]
            totals[i] += [*(scale * x for x in row), scale]
            outcomes.append(row)
    sums = np.einsum("rd,dc->rc", weights, totals, optimize=False)
    _check(np.isfinite(sums).all() and (sums[:, 4] > 0).all(), "invalid resampled totals")
    columns = [*sums[:, :4].T, *(sums[:, a] - sums[:, b] for a, b in _PAIRS)]
    values = np.column_stack(columns) / sums[:, 4:5]
    bounds = np.quantile(values[1:], [0.025, 0.975], axis=0, method="linear")
    n = int(sums[0, 4])

    def result(k):
        return dict(n=n, estimate=float(values[0, k]), ci95=bounds[:, k].tolist())

    cells = {name: result(i) for i, name in enumerate(_ARMS)}
    if not loss:
        for i, cell in enumerate(cells.values()):
            cell["count"] = int(sums[0, i])
    contrasts = {}
    for k, (a, b) in enumerate(_PAIRS, 4):
        contrast = result(k)
        if not loss and not net:
            gains = sum(row[a] > row[b] for row in outcomes)
            losses = sum(row[a] < row[b] for row in outcomes)
            contrast.update(gains=gains, losses=losses, ties=n - gains - losses)
        contrasts[f"{_ARMS[a]}_minus_{_ARMS[b]}"] = contrast
    return dict(cells=cells, contrasts=contrasts)


def _coverage(items):
    distances = [d for a in items for d in a["distances"]]
    far = [a for a in items if a["distances"] and min(a["distances"]) > _VISIBLE]
    cells = {}
    for arm in _ARMS:
        cells[arm] = dict(
            selected=sum(a["arms"][arm]["selected"] for a in items),
            complete=sum(a["arms"][arm]["selected"] == len(a["distances"]) > 0 for a in items),
            far_selected=sum(a["arms"][arm]["selected"] for a in far),
            far_complete=sum(a["arms"][arm]["selected"] == len(a["distances"]) for a in far),
            far_slots=sum(a["arms"][arm]["far_slots"] for a in items),
        )
    return dict(
        required=len(distances),
        far_required=sum(d > _VISIBLE for d in distances),
        far_queries=len(far),
        min_distance=min(distances, default=None),
        max_distance=max(distances, default=None),
        cells=cells,
    )


def _group(groups, weights, net=False):
    items = [a for group in groups for a in (group[:1] if net else group)]
    names = ["exact", "first", "causal_nll"]
    if any("stale" in a["arms"]["FF"] for a in items):
        names.append("stale")
    result = dict(
        documents=len(groups),
        queries=len(items),
        tokens=sum(a["tokens"] for a in items),
        metrics={name: _metric(groups, weights, name, net) for name in names},
    )
    if not net:
        result["coverage"] = _coverage(items)
    return result


def _panel(docs, linked):
    weights = _multiplicities(docs, linked)

    def subset(language=None, label=None):
        idx = [
            i
            for i, d in enumerate(docs)
            if language in (None, d["language"]) and label in (None, _stratum(d))
        ]
        answers = [docs[i]["answers"] for i in idx]
        draws = weights[:, idx]
        if linked:
            return _group(answers, draws)
        conditions = _CONDITIONS if label is None else _CONDITIONS[:2]
        levels = {
            name: _group([[a[j]] for a in answers], draws) for j, name in enumerate(conditions)
        }
        levels["net"] = _group(answers, draws, net=True)
        return levels

    strata = _TASKS if linked else _DEPTHS
    result = dict(overall=subset(), languages={lang: subset(lang) for lang in _LANGUAGES})
    result["tasks" if linked else "by_depth"] = {key: subset(label=key) for key in strata}
    result["by_language_task" if linked else "by_language_depth"] = {
        lang: {key: subset(lang, key) for key in strata} for lang in _LANGUAGES
    }
    return result


def summarize(records):
    """Give pointwise paired intervals and aggregate counts for every registered comparison.

    Single-key net values are original minus removed within each arm. Positive causal
    differences mean a larger loss. Gains and losses count binary changes by question.
    """
    _inventory(records)
    with np.errstate(invalid="raise", over="raise", divide="raise"):
        linked = _panel(records[:32], True)
        single = _panel(records[32:], False)
    primary = linked["overall"]["metrics"]["exact"]["contrasts"]["RF_minus_FF"].copy()
    lo, hi = primary["ci95"]
    primary["sign"] = "positive" if lo > 0 else "negative" if hi < 0 else "unresolved"
    return dict(primary=primary, linked=linked, single=single, bootstrap_seed=_SEED, draws=_DRAWS)
