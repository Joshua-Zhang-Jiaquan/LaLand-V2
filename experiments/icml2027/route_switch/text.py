"""Exact paired natural-text NLL on the two authenticated S17 suffix panels.

Each observer trace covers two successive documents, each in eight chronological
blocks. Traces alternate short then full within a batch. A mixed document requires
replay(n, doc_index), with Python int n in (4096, 16384) and zero-based doc_index
equal to 64 * domain_index + local_index in DOMAINS order. Return REPLAY keys,
each a list of eight full 32-position causal NLL sums in nats, starting at n-256.
The replay owner must preserve the original batch, order and block pairing.
Document totals check consistency but cannot authenticate within-document order.

Always uses the protected copy distribution. Lookup keeps the protected route
when declining copy. Joint falls back to lexical neural on those same blocks.
All reported losses and later-minus-earlier differences are nats per token,
including the 224 inactive positions per document. Counts describe the joint
policy. Protected positions need not change neural outputs. Only four slots per
accepted block can mix copy mass. No document IDs or decisions leave apply().
"""

import math

import numpy as np

SIZES = (4096, 16384)
DOMAINS = ("english", "chinese", "math", "qa")
CELLS = ("lexical_neural", "always", "lookup", "joint")
REPLAY = ("lexical_neural", "protected_neural", "protected_copy")
PAIRS = {f"{b}_minus_{a}": (i, j) for j, b in enumerate(CELLS) for i, a in enumerate(CELLS[:j])}
SEED = 20261229
DRAWS = 10_000


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _loss(v):
    return type(v) in (float, int) and math.isfinite(v) and v >= 0


def _choices(traces):
    _check(type(traces) is list and len(traces) == 256, "expected 128 paired batches")
    choices = np.empty((2, 256, 8), dtype=bool)
    for i, trace in enumerate(traces):
        _check(type(trace) is tuple and len(trace) == 4, "bad observer trace")
        flags = trace[3]
        _check(type(flags) is list and len(flags) == 16, "wrong batch decision count")
        for j, flag in enumerate(flags):
            keep = getattr(flag, "lookup", None)
            _check(
                type(keep) is bool
                and (
                    not keep
                    or (
                        getattr(flag, "eligible", None) is True
                        and getattr(flag, "seen", None) is True
                    )
                ),
                "invalid lookup decision",
            )
            choices[i % 2, 2 * (i // 2) + j // 8, j % 8] = keep
    return choices


def _totals(native, protected):
    for panel in (native, protected):
        _check(
            type(panel) is dict
            and set(panel) == set(map(str, SIZES))
            and all(type(rows) is list and len(rows) == 256 for rows in panel.values()),
            "incomplete text panel",
        )
    totals = np.empty((2, 256, 3), dtype=np.float64)
    for j, n in enumerate(map(str, SIZES)):
        for i, (a, b) in enumerate(zip(native[n], protected[n], strict=True)):
            _check(
                type(a) is dict
                and type(b) is dict
                and type(a.get("fingerprint")) is str
                and a["fingerprint"] == b.get("fingerprint")
                and type(a.get("suffix")) is str
                and a["suffix"] == b.get("suffix") == native["4096"][i]["suffix"],
                "unpaired document or suffix",
            )
            sums = (a.get("native_nll"), b.get("native_nll"), b.get("mixed_nll"))
            _check(all(map(_loss, sums)), "invalid document loss")
            totals[j, i] = sums
    return totals


def _document(totals, keep, replay, n, index):
    lexical, neural, copy = totals
    if not keep.any():
        return lexical, copy, neural, lexical
    if keep.all():
        return lexical, copy, copy, copy
    _check(callable(replay), "mixed decisions require block replay")
    blocks = replay(n, index)
    _check(type(blocks) is dict and set(blocks) == set(REPLAY), "missing matched replay")
    for label, total in zip(REPLAY, totals, strict=True):
        values = blocks[label]
        _check(
            type(values) is list
            and len(values) == 8
            and all(map(_loss, values))
            and abs(math.fsum(values) - total) <= 1e-7,
            "block sums disagree with authenticated document",
        )

    def chosen(fallback):
        return math.fsum(
            blocks["protected_copy" if flag else fallback][j] for j, flag in enumerate(keep)
        )

    return lexical, copy, chosen("protected_neural"), chosen("lexical_neural")


def _weights():
    # Same PCG64 integer stream as shared_dev.summary.weights(4, 64), one stratum at a time.
    rng = np.random.Generator(np.random.PCG64(SEED))
    counts = np.zeros((DRAWS, 4, 64), dtype=np.float64)
    for domain in range(4):
        ids = rng.integers(0, 64, size=(DRAWS, 64))
        np.add.at(counts[:, domain], (np.arange(DRAWS)[:, None], ids), 1)
    return counts.reshape(DRAWS, 256)


def _estimates(values, weights):
    # Form differences per document before resampling, including tiny sparse effects.
    columns = [*values.T, *(values[:, j] - values[:, i] for i, j in PAIRS.values())]
    matrix = np.column_stack(columns) / 256
    means = matrix.mean(axis=0)
    draws = (weights @ matrix) / len(values)
    _check(np.isfinite(means).all() and np.isfinite(draws).all(), "nonfinite estimate")
    limits = np.quantile(draws, (0.025, 0.975), axis=0, method="linear").T
    result = {
        label: dict(estimate=float(mean), ci95=ci.tolist())
        for label, mean, ci in zip((*CELLS, *PAIRS), means, limits, strict=True)
    }
    return dict(cells={k: result[k] for k in CELLS}, contrasts={k: result[k] for k in PAIRS})


def _counts(choices):
    documents = len(choices)
    accepted = int(choices.sum())
    return dict(
        documents=documents,
        tokens=documents * 256,
        blocks=documents * 8,
        accepted_blocks=accepted,
        declined_blocks=documents * 8 - accepted,
        protected_positions=32 * accepted,
        copy_slots=4 * accepted,
        affected_documents=int(choices.any(1).sum()),
        mixed_documents=int((choices.any(1) & ~choices.all(1)).sum()),
    )


def apply(native, protected, decisions, replay):
    """Aggregate validated panels and Observer.traces. Replay mixed decisions exactly once."""
    keep = _choices(decisions)
    totals = _totals(native, protected)
    values = np.array(
        [
            [_document(totals[j, i], keep[j, i], replay, n, i) for i in range(256)]
            for j, n in enumerate(SIZES)
        ]
    )
    weights = _weights()
    result = {}
    for j, n in enumerate(SIZES):
        domains = {}
        for i, domain in enumerate(DOMAINS):
            rows = slice(64 * i, 64 * (i + 1))
            domains[domain] = {
                **_counts(keep[j, rows]),
                **_estimates(values[j, rows], weights[:, rows]),
            }
        result[str(n)] = dict(
            **_counts(keep[j]), full=_estimates(values[j], weights), domains=domains
        )
    result["short_minus_full"] = _estimates(values[0] - values[1], weights)
    return result
