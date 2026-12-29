"""Document and training-seed bootstrap over predeclared task/language strata."""

import numpy as np

DRAWS = 10000
SEED = 2027


def _counts(rng, rows, size):
    """Draw a multinomial cluster inventory, keeping all queries of a document."""
    indices = rng.integers(size, size=(rows, size), dtype=np.int64)
    indices += np.arange(rows)[:, None] * size
    return np.bincount(indices.ravel(), minlength=rows * size).reshape(rows, size)


def _sample(group, seed_weights, stream):
    # rows are independent documents. Totals and counts are summed over all
    # questions per document before sampling. The denominator varies per draw.
    counts, totals = group
    n, seeds, batches, roles = totals.shape
    out = np.empty((DRAWS + 1, batches, roles), dtype=np.float64)
    out[0] = totals.sum(0).mean(0) / counts.sum()
    rng = np.random.default_rng([SEED, stream + 1])
    block = max(1, (2**18) // n)
    for start in range(0, DRAWS, block):
        weight = seed_weights[start : start + block]
        size = len(weight)
        draws = _counts(rng, size, n).astype(np.float64)
        questions = draws @ counts
        values = (draws @ totals.reshape(n, -1)).reshape(size, seeds, batches, roles)
        sampled = np.einsum("ds,dsbr->dbr", weight, values)
        out[start + 1 : start + size + 1] = sampled / questions[:, None, None]
    return out


def _estimate(vector):
    return dict(estimate=float(vector[0]), ci95=np.quantile(vector[1:], [0.025, 0.975]).tolist())


def _table(group, caps, roles, batches):
    rows = []
    for b, batch in enumerate(batches):
        for r, role in enumerate(roles[1:], start=1):
            series = []
            for cap, scores in zip(caps, group, strict=True):
                a, b0 = scores[:, b, 0], scores[:, b, r]
                series.append(
                    dict(
                        native_prompt_cap=cap,
                        candidate=_estimate(a),
                        comparator=_estimate(b0),
                        gain=_estimate(a - b0),
                    )
                )
            contrast = None
            if len(group) > 1:
                diff = group[-1][:, b] - group[0][:, b]
                contrast = _estimate(diff[:, 0] - diff[:, r])
            rows.append(dict(batch=batch, comparator=role, levels=series, change_in_gain=contrast))
    return rows


def summarize(groups, *, intent, roles, batches, nseeds):
    """Use identical draws across paired roles, batch sizes and repeated source sets."""
    rng = np.random.default_rng([SEED, 0])
    weights = _counts(rng, DRAWS, nseeds) / nseeds
    caps = intent["caps"]
    languages = sorted({s["language"] for s in intent["strata"]})
    shape = (len(caps), DRAWS + 1, len(batches), len(roles))
    pooled = np.zeros(shape, dtype=np.float64)
    tables = []
    for language in languages:
        indices = [i for i, s in enumerate(intent["strata"]) if s["language"] == language]
        within = np.zeros(shape, dtype=np.float64)
        for i in indices:
            for j in range(len(caps)):
                slot = i * len(caps) + j
                # Preflight and source reconciliation establish identical sorted rows
                # across lengths in the repeated design. Other strata use fresh draws.
                stream = i if intent["pairing"] == "same_sources" else slot
                within[j] += _sample(groups[slot], weights, stream)
        within /= len(indices)
        pooled += within
        tables.append(
            dict(
                language=language,
                tasks=len(indices),
                sample_sizes=[
                    dict(
                        native_prompt_cap=n,
                        items=sum(int(groups[i * len(caps) + j][0].sum()) for i in indices),
                        independent_units=sum(len(groups[i * len(caps) + j][0]) for i in indices),
                    )
                    for j, n in enumerate(caps)
                ],
                comparisons=_table(within, caps, roles, batches),
            )
        )
    return dict(
        draws=DRAWS,
        training_seeds=nseeds,
        conditional_on_single_seed=nseeds == 1,
        by_language=tables,
        macro=_table(pooled / len(languages), caps, roles, batches),
    )
