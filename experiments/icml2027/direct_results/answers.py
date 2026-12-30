"""Check two public S17 development releases without any model or individual examples.

The six key presentations share 40 documents. Their exact-match intervals admit
an independent calculation from the two language counts. Clustered linked intervals
and neural losses can only be checked for consistency from these aggregates.
"""

from hashlib import sha256
import json
from math import comb, fsum, isclose, isfinite
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3] / "results/icml2027/screens"
DIRECT = ROOT / "direct-match-generation.json"
JOINT = ROOT / "joint-generation.json"
DIRECT_SHA = "ecd54d6e1bd086657171eeca79881f8160753c6ace9c3f12c184ba7c92050b31"
JOINT_SHA = "f1172c2b0ac746eb3e0d4e246f05d945c7ce29ca8d037739af6a54406b9a97c4"
ARMS = ("lexical_neural", "joint", "local", "singleton")
LANGUAGES = ("english", "chinese")
TASKS = ("math", "related", "span", "update")
VIEWS = ("original", "removed", "latest", "unrelated", "source_shift", "query_earlier")
PAIRS = {f"{a}_minus_{b}": (a, b) for i, a in enumerate(ARMS) for b in ARMS[:i]}
PRIMARY = "singleton_minus_joint"
BASE = "joint_minus_lexical_neural"


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _count(x, limit):
    return type(x) is int and 0 <= x <= limit


def _close(a, b):
    _require(
        type(a) in (int, float) and isfinite(a) and isclose(a, b, rel_tol=0, abs_tol=1e-11),
        "inconsistent estimate or interval",
    )


def _interval(row, estimate, *, n=0, signed=False, parent=None):
    point = row["estimate"]
    low, high = row["ci95"]
    _close(point, estimate)
    _require(low <= point <= high, "interval order")
    for value in (low, high):
        _close(value, value)
        if not signed:
            _require(value >= 0, "negative level")
        if n:
            _require(abs(value) <= 1, "probability range")
            _close(value * n, round(value * n))
    if parent is not None:
        _close(point, parent["estimate"])
        for value, prior in zip((low, high), parent["ci95"], strict=True):
            _close(value, prior)


def _actions(a, n):
    _require(all(_count(value, 11 * n) for value in a.values()), "action count")
    extra, allowed = a["additional_local"], a["additional_singleton"]
    _require(
        a["queries"] == n == a["joint"] + a["lexical_pointer_on_decline"]
        and a["distinct_companion_on_decline"] <= n - a["joint"]
        and a["local_total"] == a["joint"] + extra <= n
        and a["singleton_total"] == a["joint"] + allowed
        and extra == allowed + a["vetoes"]
        and extra <= a["singleton_bucket_reads"] <= 11 * extra,
        "pointer and bucket accounting",
    )


def _group(row, old, documents, n, *, net=False):
    c, prev = row["counts"], old["counts"]
    _require(
        type(row["documents"]) is type(row["queries"]) is int
        and row["documents"] == old["documents"] == documents
        and row["queries"] == old["queries"] == n
        and c["net"] is net,
        "group dimensions",
    )
    exact = "net_exact" if net else "exact"
    values = {exact: dict(zip(ARMS, c["total"], strict=True))}
    if not net:
        values["first"] = dict(zip(ARMS, c["first"], strict=True))
        _actions(c["actions"], n)
        _require(c["actions"]["joint"] == prev["accepted"], "parent decisions")
        tokens = c["answer_tokens"]
        _require(
            _count(tokens, 4 * n)
            and tokens >= 3 * n
            and tokens == old["answer_tokens"] == prev["answer_tokens"],
            "answer token denominator",
        )
    for metric, totals in values.items():
        _require(all(_count(v, n) for v in totals.values()), "invalid count")
        for arm in ARMS[:2]:
            _require(totals[arm] == prev[f"{arm}_{metric}"], "parent count")

    if not net:
        a = c["actions"]
        maximum = {
            BASE: a["joint"],
            "local_minus_joint": a["additional_local"],
            PRIMARY: a["additional_singleton"],
            "singleton_minus_local": a["vetoes"],
            "local_minus_lexical_neural": a["local_total"],
            "singleton_minus_lexical_neural": a["singleton_total"],
        }
    successes = values[exact]
    changes = c["changes"]
    _require(changes.keys() == PAIRS.keys(), "contrast inventory")
    for name, (left, right) in PAIRS.items():
        change = changes[name]
        w, l, t = (change[k] for k in ("wins", "losses", "ties"))
        _require(
            all(_count(v, n) for v in change.values())
            and w + l + t == n
            and w - l == successes[left] - successes[right]
            and w <= min(successes[left], n - successes[right])
            and l <= min(successes[right], n - successes[left]),
            "infeasible paired changes",
        )
        if net:
            _require(change["double_losses"] == change["double_wins"] == 0, "removed has zero hits")
        else:
            first = values["first"]
            _require(
                w + l <= maximum[name] and abs(first[left] - first[right]) <= maximum[name],
                "changes exceed eligible routing decisions",
            )
        if name == BASE:
            _require(all(prev[f"{BASE}_{k}"] == v for k, v in change.items()), "parent changes")
    # Local and singleton share every original joint decision. Only vetoed
    # local copies contribute the remaining difference, with reversed sign.
    for outcome, opposite in (("wins", "losses"), ("losses", "wins")):
        _require(
            changes["local_minus_joint"][outcome]
            == changes[PRIMARY][outcome] + changes["singleton_minus_local"][opposite],
            "veto accounting",
        )

    metrics = row["metrics"]
    _require(
        set(metrics) == ({"net_exact"} if net else {"first", "exact", "causal_nll"}), "metrics"
    )
    for name, table in metrics.items():
        prior = old["metrics"][name]
        cells, diffs = table["cells"], table["contrasts"]
        _require(set(cells) == set(ARMS) and diffs.keys() == PAIRS.keys(), "estimate inventory")
        unit = 0 if name == "causal_nll" else n
        for arm, entry in cells.items():
            level = values[name][arm] / n if unit else entry["estimate"]
            parent = prior["cells"][arm] if arm in ARMS[:2] else None
            _interval(entry, level, n=unit, parent=parent)
        for label, (left, right) in PAIRS.items():
            delta = cells[left]["estimate"] - cells[right]["estimate"]
            parent = prior["contrasts"][label] if label == BASE else None
            _interval(diffs[label], delta, n=unit, signed=True, parent=parent)
            if name == exact and changes[label]["ties"] == n:
                _require(diffs[label]["ci95"] == [0, 0], "identical paired results")
    return row


def _sum(total, parts):
    """Check aligned integer columns, including each actions and changes subtable."""
    if isinstance(total, dict):
        _require(all(p.keys() == total.keys() for p in parts), "column inventory")
        for key, val in total.items():
            _sum(val, [p[key] for p in parts])
    elif isinstance(total, list):
        for value, terms in zip(total, zip(*parts, strict=True), strict=True):
            _sum(value, terms)
    elif type(total) is bool:
        _require(all(v is total for v in parts), "mixed count types")
    else:
        _require(type(total) is int and total == sum(parts), "pooled counts")


def _pool(group, parts):
    _sum(group["counts"], [p["counts"] for p in parts])
    for arm in ARMS:
        weighted = fsum(
            p["metrics"]["causal_nll"]["cells"][arm]["estimate"] * p["counts"]["answer_tokens"]
            for p in parts
        )
        _close(
            group["metrics"]["causal_nll"]["cells"][arm]["estimate"],
            weighted / group["counts"]["answer_tokens"],
        )


def _binomial_ci(events):
    """Convolve the exact empirical bootstrap laws, 20 independent draws per language."""
    weights = [1]
    for k in events:
        mass = [comb(20, i) * k**i * (20 - k) ** (20 - i) for i in range(21)]
        combined = [0] * (len(weights) + 20)
        for i, x in enumerate(weights):
            for j, y in enumerate(mass):
                combined[i + j] += x * y
        weights = combined
    total = sum(weights)
    return [
        next(i for i in range(len(weights)) if 40 * sum(weights[: i + 1]) >= cut * total)
        / (len(weights) - 1)
        for cut in (1, 39)
    ]


def _key_intervals(group, parts):
    # These published exact contrasts each have changes in just one direction.
    # This check is specific to the observed release and its discrete percentiles.
    key = "net_exact" if group["counts"]["net"] else "exact"
    metrics = group["metrics"][key]
    for i, arm in enumerate(ARMS):
        endpoints = _binomial_ci([r["counts"]["total"][i] for r in parts])
        for got, expected in zip(metrics["cells"][arm]["ci95"], endpoints, strict=True):
            _close(got, expected)
    for name, z in group["counts"]["changes"].items():
        _require(not (z["wins"] and z["losses"]), "changes in both directions")
        field = "losses" if z["losses"] else "wins"
        ci = _binomial_ci([r["counts"]["changes"][name][field] for r in parts])
        if field == "losses":
            ci = [-ci[1], -ci[0]]
        for got, expected in zip(metrics["contrasts"][name]["ci95"], ci, strict=True):
            _close(got, expected)


def _check(direct, joint):
    for data in (direct, joint):
        src = data["source"]
        _require(
            src["split"] == "development"
            and src["exploratory"] is True
            and src["eligible_for_nomination"] is src["scheduled_training"] is False
            and src["draws"] == 10000
            and src["seed"] == 20261229
            and src["kind"] == "generation"
            and src["device"] == "cpu"
            and data["execution"] is None,
            "development scope",
        )
    source, parent = direct["source"], joint["source"]
    _require(
        source["parent"] == JOINT_SHA
        and source["checkpoint"] == parent["checkpoint"]
        and source["authenticated_routes"] == parent["paired_sha256"],
        "parent linkage",
    )
    d, j = direct["results"], joint["results"]
    _require(d["column_order"] == list(ARMS), "column order")
    links, previous = d["linked"], j["linked"]
    strata = d["strata"]
    for lang in LANGUAGES:
        for task in TASKS:
            _group(strata["linked"][lang][task], j["strata"]["linked"][lang][task], 4, 64)
    for section, children, docs in (("domains", LANGUAGES, 16), ("tasks", TASKS, 8)):
        for name in children:
            row = _group(links[section][name], previous[section][name], docs, docs * 16)
            _pool(row, [strata["linked"][a][t] for a in LANGUAGES for t in TASKS if name in (a, t)])
    linked = _group(links["overall"], previous["overall"], 32, 512)
    _group(links["first_query"], previous["first_query"], 32, 32)
    _pool(linked, [links["tasks"][t] for t in TASKS])
    _pool(linked, [links["domains"][a] for a in LANGUAGES])
    _sum(d["actions"]["linked"], [linked["counts"]["actions"]])

    keys, old = d["single"], j["single"]
    for view in VIEWS:
        row = _group(keys[view], old[view], 40, 40)
        parts = [
            _group(strata["single"][a][view], j["strata"]["single"][a][view], 20, 20)
            for a in LANGUAGES
        ]
        _pool(row, parts)
        _key_intervals(row, parts)
        for part in parts:
            _key_intervals(part, [part])
    _sum(d["actions"]["single"], [keys[v]["counts"]["actions"] for v in VIEWS])
    by_language = keys["net_by_language"]
    for lang in LANGUAGES:
        partition = strata["single"][lang]
        net = _group(by_language[lang], old["net_by_language"][lang], 20, 20, net=True)
        original, removed = (partition[view]["counts"] for view in ("original", "removed"))
        diff = [a - b for a, b in zip(original["total"], removed["total"], strict=True)]
        _require(net["counts"]["total"] == diff, "language net exact")
        _require(removed["total"] == [0] * 4, "evidence removal")
        for name, change in original["changes"].items():
            _require(
                net["counts"]["changes"][name] == dict(change, double_wins=0, double_losses=0),
                "language net changes",
            )
        _key_intervals(net, [net])
    net = _group(keys["net"], old["net"], 40, 40, net=True)
    parts = [by_language[lang] for lang in LANGUAGES]
    _sum(net["counts"], [part["counts"] for part in parts])
    _key_intervals(net, parts)
    primary = net["metrics"]["net_exact"]["contrasts"][PRIMARY]
    _interval(d["independent_net"], primary["estimate"], n=40, signed=True, parent=primary)
    gains = [part["counts"]["total"][3] - part["counts"]["total"][1] for part in parts]
    _require(
        all(part["counts"]["changes"][PRIMARY]["losses"] == 0 for part in parts),
        "primary contrast requires wins and ties only",
    )
    exact = dict(estimate=sum(gains) / 40, ci95=_binomial_ci(gains))
    passed = (
        exact["ci95"][0] > 0
        and min(gains) > 0
        and linked["counts"]["total"][3] >= linked["counts"]["total"][1]
    )
    _require(d["generation_component_passed"] is passed, "generation decision")
    return dict(
        generation_component_passed=passed,
        ordinary_text_checked=False,
        eligible_for_nomination=False,
        columns=list(ARMS),
        net_gain=exact,
        net_by_language={lang: by_language[lang]["counts"]["total"] for lang in LANGUAGES},
        keys={view: keys[view]["counts"]["total"] for view in VIEWS},
        linked_by_task={task: links["tasks"][task]["counts"]["total"] for task in TASKS},
        linked_exact=linked["counts"]["total"],
        linked_answer_tokens=linked["counts"]["answer_tokens"],
        linked_causal_nll=[linked["metrics"]["causal_nll"]["cells"][a]["estimate"] for a in ARMS],
        singleton_vs_joint={
            name: row["counts"]["changes"][PRIMARY]
            for name, row in (
                ("linked", linked),
                ("original", keys["original"]),
                ("source_shift", keys["source_shift"]),
            )
        },
    )


def verify(direct, joint):
    """Authenticate the raw bytes of both public reports before parsing either."""
    _require(sha256(direct).hexdigest() == DIRECT_SHA, "direct generation digest")
    _require(sha256(joint).hexdigest() == JOINT_SHA, "joint generation digest")
    return _check(json.loads(direct), json.loads(joint))


def review():
    return verify(DIRECT.read_bytes(), JOINT.read_bytes())


if __name__ == "__main__":
    print(json.dumps(review(), sort_keys=True, allow_nan=False))
