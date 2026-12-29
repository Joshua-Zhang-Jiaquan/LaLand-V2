"""Paired development contrasts across frozen runs, clustering queries by document."""

from collections import defaultdict
import numpy as np
from data import check


def linked_effects(left, right, *, draws=10000, seed=42):
    docs = defaultdict(list)
    fingerprints = set()
    availability = tuple(row[0]["answers"][0]["selected"] is not None for row in (left, right))
    require_oracle = "oracle" in left[0]["answers"][0]
    for a, b in zip(left, right, strict=True):
        check(
            all(a[k] == b[k] for k in ("domain", "task", "id", "fingerprint")),
            "different linked documents",
        )
        key = a["domain"], a["id"]
        check(
            key not in fingerprints and len(a["answers"]) == len(b["answers"]) == 16,
            "duplicate or incomplete document",
        )
        fingerprints.add(key)
        counts = defaultdict(float)
        for i, (x, y) in enumerate(zip(a["answers"], b["answers"], strict=True)):
            check(
                x["query"] == i and all(x[k] == y[k] for k in ("query", "pages", "tokens")),
                "different linked query",
            )
            check(("oracle" in x) == ("oracle" in y) == require_oracle, "different conditions")
            check(x["tokens"] > 0 and x["pages"] > 0, "empty linked query")
            counts["answers"] += 1
            counts["tokens"] += x["tokens"]
            counts["pages"] += x["pages"]
            check(
                tuple(q["selected"] is not None for q in (x, y)) == availability,
                "mixed route availability",
            )
            check(
                all(
                    q["selected"] is None
                    or (type(q["selected"]) is int and 0 <= q["selected"] <= q["pages"])
                    for q in (x, y)
                ),
                "invalid selected count",
            )
            if all(availability):
                counts["page_recall"] += x["selected"] - y["selected"]
            for mode in ["learned", "oracle"] if require_oracle else ["learned"]:
                for name in ("first_nll", "exact", "causal_nll"):
                    k = mode + "_" + name
                    counts[k] += (x[mode][name] - y[mode][name]) * (
                        x["tokens"] if name == "causal_nll" else 1
                    )
        docs[a["domain"], a["task"]].append(counts)
    keys = sorted(docs)
    check(
        len(keys) == 8
        and len({k[0] for k in keys}) == 2
        and len({k[1] for k in keys}) == 4
        and all(len(docs[k]) == 4 for k in keys),
        "strata",
    )
    ix = np.random.default_rng(seed).integers(4, size=(8, draws, 4))

    def totals(name):
        x = np.array([[row[name] for row in docs[k]] for k in keys], dtype=np.float64)
        check(np.isfinite(x).all(), "invalid linked scores")
        return x.sum(), x[np.arange(8)[:, None, None], ix].sum((0, 2))

    denominators = {k: totals(k) for k in ("answers", "tokens", "pages")}
    check(
        [denominators[k][0] for k in ("answers", "tokens", "pages")] == [512, 1999, 768],
        "changed inventory",
    )
    out = {}
    for name in sorted(docs[keys[0]][0].keys() - denominators.keys()):
        denom = (
            "pages"
            if name == "page_recall"
            else ("tokens" if name.endswith("causal_nll") else "answers")
        )
        v, sample = totals(name)
        n, ndraw = denominators[denom]
        out[name] = dict(
            estimate=float(v / n),
            ci95=np.quantile(sample / ndraw, [0.025, 0.975]).tolist(),
            unit=denom,
        )
    return out
