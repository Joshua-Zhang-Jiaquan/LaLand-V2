"""Paired whole-document summaries for the frozen S21 loop comparison."""

import math

import numpy as np

ARMS = ("bypass", "project", "one", "two")
RMS = ("plan_rms", "project_rms", "first_rms", "second_rms")
DOMAINS = ("english", "chinese", "math", "qa")
LANGUAGES = DOMAINS[:2]
TASKS = ("span", "related", "math", "update")
LENGTHS = ("4096", "16384")
DRAWS = 10000
SEED = 20261230
_PAIRS = ((3, 2), (3, 1), (3, 0), (2, 1), (1, 0))


def _need(ok, message):
    if not ok:
        raise ValueError(message)


def _keys(row, keys):
    _need(type(row) is dict and set(row) == set(keys), "unexpected fields")


def _count(rows, size):
    _need(type(rows) is list and len(rows) == size, "incomplete population")


def _identity(row, domain, index):
    _need(
        row["domain"] == domain and type(row["index"]) is int and row["index"] == index,
        "misordered or repeated document",
    )


def _number(x):
    _need(type(x) is float and math.isfinite(x) and x >= 0, "invalid NLL or RMS")
    return x


def _samples(groups):
    """First row holds observed sums. Remaining rows are stratified bootstrap sums."""
    data = np.asarray(groups, dtype=np.float64)
    n, width = data.shape[:2]
    result = np.empty((n, DRAWS + 1, *data.shape[2:]))
    result[:, 0] = data.sum(axis=1)
    rng = np.random.Generator(np.random.PCG64(SEED))
    # Consecutive slices of the registered [stratum, draw, document] array.
    # Keep only one stratum's multiplicity matrix live at a time.
    offsets = width * np.arange(DRAWS)[:, None]
    for i, docs in enumerate(data):
        picks = rng.integers(0, width, size=(DRAWS, width))
        picks += offsets
        freq = np.bincount(picks.ravel(), minlength=picks.size).reshape(picks.shape)
        np.einsum("bd,d...->b...", freq, docs, out=result[i, 1:], optimize=False)
        del picks, freq
    _need(np.isfinite(result).all(), "nonfinite resampled totals")
    return result


def _estimates(names, values):
    _need(np.isfinite(values).all(), "invalid paired scores")
    bounds = np.quantile(values[1:], [0.025, 0.975], axis=0, method="linear").T
    return {
        name: dict(estimate=float(value), ci95=ci.tolist())
        for name, value, ci in zip(names, values[0], bounds, strict=True)
    }


def _metric(values):
    names = [f"{ARMS[i]}_minus_{ARMS[j]}" for i, j in _PAIRS]
    delta = np.column_stack([values[:, i] - values[:, j] for i, j in _PAIRS])
    return dict(arms=_estimates(ARMS, values), contrasts=_estimates(names, delta))


def _cell(cell):
    _keys(cell, ("loss", "first", "rms"))
    for field in ("loss", "first"):
        _keys(cell[field], ARMS)
    _keys(cell["rms"], RMS)
    loss = [_number(cell["loss"][a]) for a in ARMS]
    first = [_number(cell["first"][a]) for a in ARMS]
    _need(
        all(0 < n and f <= n for n, f in zip(loss, first, strict=True)),
        "invalid blocked loss totals",
    )
    return [loss, first, [_number(cell["rms"][k]) for k in RMS]]


def _text_group(values, documents, include_rms):
    mean = values / documents
    result = dict(
        documents=documents,
        tokens=256 * documents,
        loss=_metric(mean[:, 0] / 256),
        first=_metric(mean[:, 1] / 8),
    )
    if include_rms:
        result["rms"] = _estimates(RMS, mean[:, 2])
    return result


def text(rows):
    """Compare matched lengths on 64 ordered documents from each of four domains."""
    _count(rows, 256)
    cells = []
    for i, row in enumerate(rows):
        _keys(row, ("domain", "index", *LENGTHS))
        _identity(row, DOMAINS[i // 64], i % 64)
        cells.append([_cell(row[cap]) for cap in LENGTHS])
    raw = np.asarray(cells).reshape(4, 64, 2, 3, 4)
    diff = raw[:, :, :1] - raw[:, :, 1:]
    samples = _samples(np.concatenate([raw, diff], axis=2))
    overall = samples.sum(axis=0)

    def length(j):
        return dict(
            overall=_text_group(overall[:, j], 256, j < 2),
            domains={d: _text_group(samples[i, :, j], 64, j < 2) for i, d in enumerate(DOMAINS)},
        )

    return dict(
        seed=SEED,
        draws=DRAWS,
        lengths={name: length(j) for j, name in enumerate(LENGTHS)},
        short_minus_full=length(2),
    )


def _query(query, *, single):
    _keys(query, ("tokens", "scores"))
    n = query["tokens"]
    _need(type(n) is int and n in (3, 4) and (not single or n == 4), "wrong answer length")
    scores = query["scores"]
    _keys(scores, ARMS)
    for record in scores.values():
        _keys(record, ("loss", "first", "exact"))
        _number(record["loss"])
        for field in ("first", "exact"):
            x = record[field]
            _need(type(x) is int and x in (0, 1), "invalid outcome bit")
    return [n] + [scores[a][field] for field in ("loss", "first", "exact") for a in ARMS]


def _generation_groups(samples, *, linked):
    per_language = 4 if linked else 1

    def group(indices):
        documents = len(indices) * (4 if linked else 20)
        queries = documents * (16 if linked else 1)
        sums = samples[list(indices)].sum(axis=0)
        # Token totals vary across linked documents and must be resampled too.
        return dict(
            documents=documents,
            queries=queries,
            tokens=int(sums[0, 0]),
            loss=_metric(sums[:, 1:5] / sums[:, :1]),
            first=_metric(sums[:, 5:9] / queries),
            exact=_metric(sums[:, 9:13] / queries),
        )

    result = dict(
        overall=group(range(len(samples))),
        languages={
            lang: group(range(i * per_language, (i + 1) * per_language))
            for i, lang in enumerate(LANGUAGES)
        },
    )
    if linked:
        result["tasks"] = {task: group((j, j + 4)) for j, task in enumerate(TASKS)}
    return result


def generation(linked, single):
    """Resample the linked and single panels separately, pairing all arms and conditions."""
    _count(linked, 32)
    _count(single, 40)
    by_task = [[] for _ in range(8)]
    for i, doc in enumerate(linked):
        _keys(doc, ("domain", "index", "task", "answers"))
        _identity(doc, LANGUAGES[i // 16], 20 + i % 16)
        _need(doc["task"] == TASKS[i % 4], "wrong task order")
        _count(doc["answers"], 16)
        totals = np.sum([_query(q, single=False) for q in doc["answers"]], axis=0)
        by_task[4 * (i // 16) + i % 4].append(totals)
    trials = []
    for i, doc in enumerate(single):
        _keys(doc, ("domain", "index", "intact", "removed"))
        _identity(doc, LANGUAGES[i // 20], i % 20)
        a, b = (_query(doc[k], single=True) for k in ("intact", "removed"))
        # A paired difference still represents one presentation of four scored tokens.
        delta = [4] + [x - y for x, y in zip(a[1:], b[1:], strict=True)]
        trials.append([a, b, delta])
    samples = _samples([trials[:20], trials[20:]])
    return dict(
        seed=SEED,
        draws=DRAWS,
        linked=_generation_groups(_samples(by_task), linked=True),
        single={
            name: _generation_groups(samples[:, :, i], linked=False)
            for i, name in enumerate(("intact", "removed", "intact_minus_removed"))
        },
    )
