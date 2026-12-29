"""Validate private paired rows and derive aggregate-only descriptive comparisons."""

import hashlib
import json
import math

import numpy as np

from data import check
from evaluation import linked
from .panel import MODES, CONDITIONS, ROLES, ranks


def digest(record):
    return hashlib.sha256(
        json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def hex_id(value):
    return (
        isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)
    )


def ordered(parts):
    world = len(parts)
    check(
        world > 0
        and sorted(p["rank"] for p in parts) == list(range(world))
        and all(p["world"] == world for p in parts),
        "incomplete worker set",
    )

    def key(doc):
        return linked.LANGUAGES.index(doc["domain"]), doc["id"]

    records = sorted([row for part in parts for row in part["linked"]], key=key)
    single = sorted(
        [row for part in parts for row in part["single"]], key=lambda x: key(x["identity"])
    )
    return dict(linked=records, single=single)


def verify_row(row, name):
    expected = {"tokens", "support", "prefix_pages", "same_prediction", *MODES}
    check(
        set(row) == expected | ({"query"} if name in linked.TASKS else set()),
        "unexpected row schema",
    )
    n = row["prefix_pages"]
    check(
        type(n) is int
        and 4 <= n <= 1022
        and n % 2 == 0
        and row["tokens"] in (3, 4)
        and row["same_prediction"] in (0, 1),
        "invalid observation dimensions",
    )
    support = row["support"]
    check(
        set(support) == set(ROLES[name])
        and len(set(support.values())) == len(support)
        and all(type(v) is int and 0 <= v < n - 1 for v in support.values()),
        "invalid role inventory",
    )
    if name in CONDITIONS:
        check(n == 1022 and row["tokens"] == 4, "single-key alignment")
    else:
        check(
            all(v % 8 == 0 and (n - v) * 16 > 4096 for v in support.values()),
            "invalid linked support",
        )
    stale = "stale" in support
    for mode in MODES:
        m = row[mode]
        pair = m["pair"]
        check(
            set(m) == {"pair", "rank", "score"}
            and type(pair) is list
            and len(pair) == len(set(pair)) == 2
            and all(type(v) is int and 0 <= v < n - 1 for v in pair)
            and m["rank"] == ranks(pair, support),
            "invalid selected pair or rank",
        )
        score = m["score"]
        bits = {"first", "exact"} | ({"stale"} if stale else set())
        check(
            set(score) == bits | {"first_nll", "causal_nll", "masked_nll"}
            and all(type(v) in (float, int) and math.isfinite(v) and v >= 0 for v in score.values())
            and all(type(score[k]) is int and score[k] in (0, 1) for k in bits)
            and score["exact"] + score.get("stale", 0) <= 1,
            "invalid per-answer score",
        )
    live, protected = (row[k] for k in MODES)
    check(live["pair"][0] == protected["pair"][0], "changed protected rank")
    if live["pair"] == protected["pair"]:
        check(live == protected and row["same_prediction"], "equal pair changed results")
    if row["same_prediction"]:
        check(
            all(live["score"].get(k) == protected["score"].get(k) for k in ("exact", "stale")),
            "equal prediction changed correctness",
        )
    check(
        not all(row[k]["score"]["exact"] for k in MODES) or row["same_prediction"],
        "inconsistent exact match",
    )


def complete(row, mode):
    observed = [rank for name, rank in row[mode]["rank"].items() if name != "stale"]
    return int(all(observed)) if observed else None


def summary(rows):
    n = len(rows)
    check(n > 0, "empty score group")
    tokens = sum(r["tokens"] for r in rows)
    out = dict(
        queries=n,
        tokens=tokens,
        changed_pair=sum(r["lexical"]["pair"] != r["protected"]["pair"] for r in rows),
        changed_answer=sum(1 - r["same_prediction"] for r in rows),
    )
    role_names = sorted(set().union(*(r["support"] for r in rows)))
    for mode in MODES:
        scores = [r[mode]["score"] for r in rows]
        counts = dict(
            first=sum(v["first"] for v in scores),
            exact=sum(v["exact"] for v in scores),
            first_nll=sum(v["first_nll"] for v in scores) / n,
        )
        for k in ("masked_nll", "causal_nll"):
            counts[k] = sum(r[mode]["score"][k] * r["tokens"] for r in rows) / tokens
        stale = [v["stale"] for v in scores if "stale" in v]
        if stale:
            counts.update(stale=sum(stale), stale_queries=len(stale))
        if role_names:
            full = [r for r in rows if complete(r, mode)]
            counts.update(
                complete_hits=len(full),
                exact_given_complete_count=sum(r[mode]["score"]["exact"] for r in full),
            )
            counts["ranks"] = {}
            for role in role_names:
                locations = [r[mode]["rank"][role] for r in rows if role in r["support"]]
                counts["ranks"][role] = dict(
                    first=locations.count(1), second=locations.count(2), missing=locations.count(0)
                )
        out[mode] = counts
    for name, fn in (("exact", lambda r, m: r[m]["score"]["exact"]), ("complete", complete)):
        if name == "complete" and not role_names:
            continue
        changes = [fn(r, "protected") - fn(r, "lexical") for r in rows]
        out[name + "_gains"] = changes.count(1)
        out[name + "_losses"] = changes.count(-1)
    if role_names:
        gained = [r for r in rows if complete(r, "protected") and not complete(r, "lexical")]
        out["newly_complete_exact"] = {
            k: sum(r[k]["score"]["exact"] for r in gained) for k in MODES
        }
    return out


def paired(groups):
    """Resample entire documents within each fixed language and task stratum."""
    n = len(groups[0])
    check(n > 0 and all(len(g) == n for g in groups), "unbalanced document groups")
    methods = ["first", "exact", "causal_nll", "masked_nll", "first_nll"]
    if groups[0][0][0]["support"]:
        methods.append("complete")
    if all("stale" in doc[0]["support"] for group in groups for doc in group):
        methods.append("stale")

    def delta(r, k):
        if k == "complete":
            return complete(r, "protected") - complete(r, "lexical")
        return r["protected"]["score"][k] - r["lexical"]["score"][k]

    def values(doc, k):
        w = [r["tokens"] if k in ("causal_nll", "masked_nll") else 1 for r in doc]
        return sum(delta(r, k) * v for r, v in zip(doc, w, strict=True)), sum(w)

    indices = np.random.default_rng(42).integers(0, n, size=(len(groups), 10000, n))
    results = {}
    for k in methods:
        x = np.asarray([[values(doc, k) for doc in group] for group in groups], dtype=np.float64)
        draws = x[np.arange(len(groups))[:, None, None], indices].sum((0, 2))
        a, b = x.sum((0, 1))
        results[k] = dict(
            estimate=float(a / b),
            ci95=np.quantile(draws[:, 0] / draws[:, 1], [0.025, 0.975]).tolist(),
        )
    return results


def summarize(private):
    check(set(private) == {"linked", "single"}, "unexpected private inventory")
    docs = private["linked"]
    check(
        [(linked.LANGUAGES.index(d["domain"]), d["id"], d["task"]) for d in docs]
        == linked._inventory()
        and linked._commitment(docs) == linked.BINDINGS,
        "unmatched linked development inputs",
    )
    for doc in docs:
        answers = doc["answers"]
        check(
            set(doc) == {"domain", "id", "task", "fingerprint", "answers"}
            and [a["query"] for a in answers] == list(range(16))
            and all(a["prefix_pages"] == 902 + 8 * j for j, a in enumerate(answers)),
            "incomplete linked document",
        )
        for row in answers:
            verify_row(row, doc["task"])
    check(sum(a["tokens"] for d in docs for a in d["answers"]) == 1999, "linked answer inventory")

    def linked_group(records):
        groups = [
            [d["answers"] for d in records if d["task"] == task and d["domain"] == domain]
            for domain in linked.LANGUAGES
            for task in linked.TASKS
        ]
        return dict(
            counts=summary([r for d in records for r in d["answers"]]),
            protected_minus_lexical=paired([g for g in groups if g]),
        )

    linked_out = dict(
        overall=linked_group(docs),
        tasks={t: linked_group([d for d in docs if d["task"] == t]) for t in linked.TASKS},
        languages={
            lang: summary([r for d in docs if d["domain"] == lang for r in d["answers"]])
            for lang in linked.LANGUAGES
        },
    )
    cases = private["single"]
    check(
        [(r["identity"]["domain"], r["identity"]["id"]) for r in cases]
        == [(lang, j) for lang in linked.LANGUAGES for j in range(20)],
        "single-key inventory",
    )
    for case in cases:
        ident = case["identity"]
        check(
            set(case) == {"identity", "scores"}
            and set(case["scores"]) == set(CONDITIONS)
            and set(ident) == {"domain", "id", "source", "targets"}
            and all(hex_id(ident[k]) for k in ("source", "targets")),
            "invalid single-key identity",
        )
        for name, row in case["scores"].items():
            verify_row(row, name)
        entries = case["scores"]
        check(
            entries["original"]["support"]["reply"] == entries["latest"]["support"]["stale"]
            and entries["latest"]["support"]["reply"] == 1014
            and entries["unrelated"]["support"]["reply"] == 1006,
            "unmatched single-key layout",
        )
    singles = {}
    for name in CONDITIONS:
        groups = [
            [[r["scores"][name]] for r in cases if r["identity"]["domain"] == lang]
            for lang in linked.LANGUAGES
        ]
        singles[name] = dict(
            counts=summary([r["scores"][name] for r in cases]),
            protected_minus_lexical=paired(groups),
        )
    return dict(
        linked=linked_out,
        single=singles,
        paired_inputs=digest(dict(linked=linked.BINDINGS, single=[r["identity"] for r in cases])),
    )
