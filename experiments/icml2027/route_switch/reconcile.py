"""Reconcile aggregate route comparisons against two independently pinned result trees.

The caller authenticates the parents and checks individual document identities
before aggregation. These checks use only public margins, estimates and intervals.
"""

import math
from functools import wraps

LANGUAGES = ("english", "chinese")
TASKS = ("span", "related", "math", "update")
VIEWS = ("original", "removed", "latest", "unrelated", "source_shift", "query_earlier")
DOMAINS = (*LANGUAGES, "math", "qa")
LENGTHS = ("4096", "16384")
CELLS = ("lexical_neural", "always", "lookup", "joint")
PAIRS = {f"{b}_minus_{a}": (b, a) for i, b in enumerate(CELLS) for a in CELLS[:i]}
PRIMARY = "joint_minus_lexical_neural"
PARENT = "protected_copy_minus_lexical_neural"


def _need(test, reason):
    if not test:
        raise ValueError(reason)


def _public(fn):
    @wraps(fn)
    def validate(result, shared, lookup):
        try:
            return fn(result, shared, lookup)
        except (KeyError, TypeError, IndexError, OverflowError, AttributeError) as exc:
            raise ValueError("malformed aggregate record") from exc

    return validate


def _keys(row, names):
    _need(type(row) is dict and row.keys() == set(names), "wrong aggregate fields")


def _integer(x, hi, lo=0):
    _need(type(x) is int and lo <= x <= hi, "wrong count")
    return x


def _number(x):
    _need(type(x) in (int, float) and math.isfinite(x), "nonfinite metric")
    return x


def _close(x, y):
    _need(abs(_number(x) - _number(y)) <= 1e-10, "inconsistent paired estimates")


def _point(x, names=("estimate", "ci95")):
    _keys(x, names)
    value, limits = (x[k] for k in names)
    _need(type(limits) is list and len(limits) == 2 and limits[0] <= limits[1], "bad interval")
    return tuple(_number(y) for y in (value, *limits))


def _equal(a, b):
    for x, y in zip(a, b, strict=True):
        _close(x, y)


def _metric(metric, shared=None, *, positive=False):
    """Check all six signs and both shared source columns with paired intervals."""
    _keys(metric, ("cells", "contrasts"))
    _keys(metric["cells"], CELLS)
    _keys(metric["contrasts"], PAIRS)
    z = {k: _point(v) for table in metric.values() for k, v in table.items()}
    for name, (b, a) in PAIRS.items():
        _close(z[name][0], z[b][0] - z[a][0])
    if positive:
        _need(all(min(z[k]) >= 0 for k in CELLS), "negative loss")
    if shared is not None:
        _equal(z["lexical_neural"], _point(shared["cells"]["lexical_neural"]))
        _equal(z["always"], _point(shared["cells"]["protected_copy"]))
        _equal(z["always_minus_lexical_neural"], _point(shared["contrasts"][PARENT]))
    return z


def _same_route(z, x, y):
    _equal(z[x], z[y])
    _equal(z[f"{x}_minus_{y}"], (0, 0, 0))


def _rates(c, n, *, net=False):
    """Check binary transitions and account for two-point changes in paired nets."""
    fields = {"queries"}
    _integer(c["queries"], n, n)
    if not net:
        fields.update(
            (
                "answer_tokens",
                "accepted",
                "declined",
                "eligible",
                "seen_eligible",
                "distinct_accepted",
                "acceptance_rate",
                "accepted_address_accuracy",
                "accepted_correct_address",
                "accepted_wrong_address",
            )
        )
        _integer(c["answer_tokens"], 4 * n, 3 * n)
        accepted = _integer(c["accepted"], n)
        _integer(c["declined"], n - accepted, n - accepted)
        _integer(c["seen_eligible"], _integer(c["eligible"], n), accepted)
        _integer(c["distinct_accepted"], accepted, int(accepted > 0))
        right = _integer(c["accepted_correct_address"], accepted)
        _integer(c["accepted_wrong_address"], accepted - right, accepted - right)
        _close(c["acceptance_rate"], accepted / n)
        if accepted:
            _close(c["accepted_address_accuracy"], right / accepted)
        else:
            _need(c["accepted_address_accuracy"] is None, "empty address denominator")
        for cell in CELLS:
            fields.add(cell + "_first")
            _integer(c[cell + "_first"], n)
    suffix = "_net_exact" if net else "_exact"
    values = {}
    for cell in CELLS:
        fields.add(cell + suffix)
        values[cell] = _integer(c[cell + suffix], n, -n if net else 0)
    for name, (b, a) in PAIRS.items():
        fields.update(name + "_" + k for k in ("wins", "losses", "ties", "win_rate", "loss_rate"))
        wins = _integer(c[name + "_wins"], n)
        losses = _integer(c[name + "_losses"], n - wins)
        rest = n - wins - losses
        _integer(c[name + "_ties"], rest, rest)
        _close(c[name + "_win_rate"], wins / n)
        _close(c[name + "_loss_rate"], losses / n)
        change = wins - losses
        if net:
            fields.update((name + "_double_wins", name + "_double_losses"))
            change += _integer(c[name + "_double_wins"], wins) - _integer(
                c[name + "_double_losses"], losses
            )
        else:
            _need(
                wins <= min(values[b], n - values[a]) and losses <= min(values[a], n - values[b]),
                "impossible wins",
            )
            limit = accepted if name == PRIMARY else c["declined"] if a != "lexical_neural" else n
            _need(
                wins + losses <= limit and abs(c[b + "_first"] - c[a + "_first"]) <= limit,
                "switch support",
            )
        _need(change == values[b] - values[a], "inconsistent changes")
    _keys(c, fields)
    if not net:
        # On acceptance joint equals both protected arms. On decline it equals lexical.
        for route in ("always", "lookup"):
            for win, loss in (("wins", "losses"), ("losses", "wins")):
                _need(
                    c[f"{route}_minus_lexical_neural_{win}"]
                    == c[f"{PRIMARY}_{win}"] + c[f"joint_minus_{route}_{loss}"],
                    "incompatible complementary wins",
                )


def _group(row, docs, n, parents=None, *, net=False, short=0):
    """Only arithmetic answers may use three tokens. Each other answer has four."""
    required = ("documents", "queries", "metrics", "counts")
    _keys(row, required if net else (*required, "answer_tokens"))
    c = row["counts"]
    _rates(c, n, net=net)
    if not net:
        _integer(row["answer_tokens"], 4 * n, 4 * n - short)
        _need(row["answer_tokens"] == c["answer_tokens"], "wrong answer denominator")
    for rec in (row, *(parents or ())):
        _integer(rec["documents"], docs, docs)
        _integer(rec["queries"], n, n)
        _keys(rec["metrics"], ("net_exact",) if net else ("exact", "first", "causal_nll"))
    for field, metric in row["metrics"].items():
        old = [p["metrics"][field] for p in parents] if parents else []
        z = _metric(metric, old[0] if parents else None, positive=field == "causal_nll")
        if parents:
            for key in ("always", "lookup"):
                _equal(z[key], _point(old[1]["cells"][key]))
            _equal(z["lookup_minus_always"], _point(old[1]["contrasts"]["lookup_minus_always"]))
            _equal(_point(old[0]["cells"]["protected_neural"]), _point(old[1]["cells"]["neural"]))
        if field != "causal_nll":
            for key in CELLS:
                _close(z[key][0], c[key + "_" + field] / n)
                _need((-1 if net else 0) <= min(z[key]) <= max(z[key]) <= 1, "impossible rate")
            for key, (b, a) in PAIRS.items():
                limit = 2 if net else 1
                _need(max(map(abs, z[key])) <= limit, "impossible difference")
                if field != "first" and c[key + "_ties"] == n:
                    _same_route(z, b, a)
        if not net:
            if c["accepted"] == 0:
                _same_route(z, "joint", "lexical_neural")
            if c["declined"] == 0:
                _same_route(z, "joint", "always")
                _same_route(z, "lookup", "always")


def _pool(c, parts, row=None):
    """Sum disjoint margins and recover each token-weighted loss."""
    for k, v in c.items():
        if k == "distinct_accepted":
            counts = [part["counts"][k] for part in parts]
            _need(max(counts) <= v <= sum(counts), "signature support")
        elif not k.endswith("_rate") and k != "accepted_address_accuracy":
            _need(v == sum(part["counts"][k] for part in parts), "unpaired subtotals")
    if row and "answer_tokens" in row:
        for key, score in row["metrics"]["causal_nll"]["cells"].items():
            numerator = math.fsum(
                p["metrics"]["causal_nll"]["cells"][key]["estimate"] * p["answer_tokens"]
                for p in parts
            )
            _close(score["estimate"], numerator / row["answer_tokens"])


def _previous(c, parent):
    for k, old in (
        ("queries", "queries"),
        ("accepted", "lookup"),
        ("accepted_correct_address", "lookup_correct_address"),
        ("accepted_wrong_address", "lookup_wrong_address"),
        ("always_exact", "always_exact"),
        ("lookup_exact", "lookup_exact"),
        ("lookup_minus_always_wins", "lookup_minus_always_wins"),
        ("lookup_minus_always_losses", "lookup_minus_always_losses"),
    ):
        _integer(parent[old], c[k], c[k])


def _coverage(row, n, accepted):
    _integer(row["queries"], n, n)
    _integer(row["seen_eligible"], _integer(row["eligible"], n), accepted)
    for key in ("accepted", "seen"):
        _integer(row["lookup"][key], accepted, accepted)
    _integer(row["lookup"]["distinct"], accepted, int(accepted > 0))


def _net(net, views):
    original, removed = (views[k]["counts"] for k in ("original", "removed"))
    for comparison in PAIRS:
        for up, down in (("wins", "losses"), ("losses", "wins")):
            a, b = original[comparison + "_" + up], removed[comparison + "_" + down]
            double = net["counts"][comparison + "_double_" + up]
            count = net["counts"][comparison + "_" + up]
            _need(double <= min(a, b) and count + double <= a + b, "incompatible net changes")
    for cell in CELLS:
        field = cell + "_exact"
        _need(
            net["counts"][cell + "_net_exact"]
            == views["original"]["counts"][field] - views["removed"]["counts"][field],
            "changed original-minus-removed effect",
        )


def _direct(report, main):
    c = main["counts"]
    expected = dict(
        documents=32,
        queries=512,
        seed=20261229,
        draws=10000,
        accepted=c["accepted"],
        wins=c[PRIMARY + "_wins"],
        losses=c[PRIMARY + "_losses"],
    )
    _keys(report, (*expected, "estimate", "ci95"))
    for k, v in expected.items():
        _integer(report[k], v, v)
    stat = main["metrics"]["exact"]["contrasts"][PRIMARY]
    _equal(_point(stat), _point({k: report[k] for k in ("estimate", "ci95")}))
    _need((stat["ci95"][0] > 0) == (report["ci95"][0] > 0), "different linked decisions")


@_public
def generation(result, shared, lookup):
    """True requires a positive lower linked endpoint and no mean net single-key loss."""
    _keys(result, ("linked", "single", "strata", "totals", "reproduction"))
    _keys(result["strata"], ("linked", "single"))
    _keys(result["totals"], ("linked", "single"))
    for family in ("linked", "single"):
        _keys(result["strata"][family], LANGUAGES)
    links, single = result["linked"], result["single"]
    _keys(lookup["tasks"], TASKS)
    _keys(lookup["conditions"], VIEWS)
    _keys(links, ("overall", "first_query", "domains", "tasks"))
    _keys(links["tasks"], TASKS)
    _keys(links["domains"], LANGUAGES)
    _keys(single, (*VIEWS, "net", "net_by_language"))
    _keys(single["net_by_language"], LANGUAGES)

    def parents(family, *path):
        pair = [shared[family], lookup[family]]
        for name in path:
            pair = [x[name] for x in pair]
        return pair

    main = links["overall"]
    _group(main, 32, 512, parents("linked", "overall"), short=128)
    _group(links["first_query"], 32, 32, parents("linked", "first_query"), short=8)
    _direct(result["reproduction"], main)
    for key, count in links["first_query"]["counts"].items():
        if not key.endswith("_rate") and key != "accepted_address_accuracy":
            _need(count <= main["counts"][key], "first query subset")
    by_task, by_view = result["strata"]["linked"], result["strata"]["single"]
    for d in LANGUAGES:
        _keys(by_task[d], TASKS)
        _keys(by_view[d], VIEWS)
        for task in TASKS:
            _group(by_task[d][task], 4, 64, short=64 if task == "math" else 0)
        row = links["domains"][d]
        _group(row, 16, 256, parents("linked", "domains", d), short=64)
        _pool(row["counts"], list(by_task[d].values()), row)
        for view in VIEWS:
            _group(by_view[d][view], 20, 20)
        net = single["net_by_language"][d]
        _group(net, 20, 20, parents("single", "net_by_language", d), net=True)
        _net(net, by_view[d])

    for task, row in links["tasks"].items():
        _group(row, 8, 128, parents("linked", "tasks", task), short=128 if task == "math" else 0)
        _previous(row["counts"], lookup["tasks"][task])
        _pool(row["counts"], [by_task[d][task] for d in LANGUAGES], row)
    for cut in ("tasks", "domains"):
        _pool(main["counts"], list(links[cut].values()), main)
    for view in VIEWS:
        row = single[view]
        _group(row, 40, 40, parents("single", view))
        _previous(row["counts"], lookup["conditions"][view])
        _pool(row["counts"], [by_view[d][view] for d in LANGUAGES], row)
    net = single["net"]
    _group(net, 40, 40, parents("single", "net"), net=True)
    _net(net, single)
    _pool(net["counts"], list(single["net_by_language"].values()))
    for family, docs, n in (("linked", 32, 512), ("single", 40, 240)):
        c = result["totals"][family].copy()
        _integer(c.pop("documents"), docs, docs)
        _rates(c, n)
        _previous(c, lookup["totals"][family])
        support = lookup["coverage"][family]
        _coverage(support, n, c["accepted"])
        _need(
            c["eligible"] == support["eligible"]
            and c["seen_eligible"] == support["seen_eligible"]
            and c["distinct_accepted"] == support["lookup"]["distinct"],
            "wrong coverage",
        )
        if family == "linked":
            _need(c == main["counts"], "wrong linked totals")
        else:
            _pool(c, [single[k] for k in VIEWS])

    return (
        main["metrics"]["exact"]["contrasts"][PRIMARY]["ci95"][0] > 0
        and net["counts"]["joint_net_exact"] >= net["counts"]["lexical_neural_net_exact"]
    )


_BLOCK_COUNTS = (
    "documents",
    "tokens",
    "blocks",
    "accepted_blocks",
    "declined_blocks",
    "protected_positions",
    "copy_slots",
    "affected_documents",
    "mixed_documents",
)


def _inventory(row, documents):
    blocks = 8 * documents
    k = _integer(row["accepted_blocks"], blocks)
    expected = (documents, documents * 256, blocks, k, blocks - k, 32 * k, 4 * k)
    for key, value in zip(_BLOCK_COUNTS[:7], expected, strict=True):
        _integer(row[key], value, value)
    affected = _integer(row["affected_documents"], documents)
    mixed = _integer(row["mixed_documents"], affected)
    _integer(k - 8 * (affected - mixed), 7 * mixed, mixed)
    return k


def _reverse(z):
    return -z[0], -z[2], -z[1]


def _text_metric(row, parent, effects, *, domain=None, shift=False, identified=True):
    """Match each parent mean and both sampling endpoints, including paired changes."""
    metrics = {k: row[k] for k in ("cells", "contrasts")}
    z = _metric(metrics, parent, positive=not shift)
    neural = _point(parent["cells"]["protected_neural"])
    measured = {
        "full_nll": z["lookup"],
        "minus_lexical": z["lookup_minus_lexical_neural"],
        "minus_always": z["lookup_minus_always"],
        "minus_protected": (z["lookup"][0] - neural[0],),
    }
    _keys(effects, measured)
    for label, actual in measured.items():
        interval = effects[label]
        if not shift:
            _keys(interval["domains"], DOMAINS)
            interval = interval["domains"][domain] if domain else interval["overall"]
        _keys(interval, ("lower", "upper"))
        low, high = (_point(interval[k], ("mean", "interval95")) for k in ("lower", "upper"))
        if identified:
            _equal(low, high)
        # A lookup endpoint may be limited by the original document sums. A
        # matched replay must lie between the corresponding paired endpoints.
        for i, value in enumerate(actual):
            _need(low[i] - 1e-9 <= value <= high[i] + 1e-9, "outside lookup identification bounds")
    return z


def _policy(z, k, blocks, parent):
    if k == 0:
        _same_route(z, "joint", "lexical_neural")
        _equal(z["lookup"], _point(parent["cells"]["protected_neural"]))
        _equal(z["lookup_minus_lexical_neural"], _point(parent["contrasts"]["route_neural"]))
        _equal(z["joint_minus_lookup"], _reverse(z["lookup_minus_lexical_neural"]))
        _equal(z["joint_minus_always"], _reverse(z["always_minus_lexical_neural"]))
    if k == blocks:
        _same_route(z, "lookup", "always")
        _same_route(z, "joint", "always")


def _text_length(row, shared, prior, coverage):
    _keys(row, (*_BLOCK_COUNTS, "full", "domains"))
    _keys(row["domains"], DOMAINS)
    _keys(shared["domains"], DOMAINS)
    k = _inventory(row, 256)
    _coverage(coverage, 2048, k)
    for key in ("documents", "tokens"):
        _integer(shared[key], row[key], row[key])
    for key in ("documents", "tokens", "blocks", "affected_documents"):
        _integer(prior[key], row[key], row[key])
    _integer(prior["active_blocks"], k, k)
    _integer(prior["ambiguous_documents"], row["mixed_documents"])
    _integer(prior["touched"], 4 * k, 4 * k)
    _integer(prior["correct_top"], 4 * k)
    _integer(prior["wrong_top"], 4 * k - prior["correct_top"], 4 * k - prior["correct_top"])
    _integer(prior["supported"], 4 * k, prior["correct_top"])

    effects = prior["effects"]
    _keys(row["full"], ("cells", "contrasts"))
    identified = prior["ambiguous_documents"] == 0
    full = _text_metric(row["full"], shared["full"], effects, identified=identified)
    _policy(full, k, 2048, shared["full"])
    for cell in ("lexical_neural", "protected_neural", "protected_copy"):
        idle, active = (
            shared[scope]["cells"][cell]["estimate"] for scope in ("inactive", "active")
        )
        _close(shared["full"]["cells"][cell]["estimate"], (224 * idle + 32 * active) / 256)
    cuts = []
    affected = []
    for domain, group in row["domains"].items():
        _keys(group, (*_BLOCK_COUNTS, "cells", "contrasts"))
        num = _inventory(group, 64)
        parent = shared["domains"][domain]
        part = _text_metric(group, parent, effects, domain=domain, identified=identified)
        _policy(part, num, 512, parent)
        cuts.append(part)
        if num:
            affected.append(part)
    for key in _BLOCK_COUNTS:
        _need(row[key] == sum(v[key] for v in row["domains"].values()), "wrong domain totals")
    for name in CELLS:
        _close(full[name][0], math.fsum(part[name][0] for part in cuts) / 4)
    if len(affected) == 1:
        # All other paired differences vanish on every draw.
        _equal(full[PRIMARY], tuple(x / 4 for x in affected[0][PRIMARY]))
    return full


@_public
def text(result, shared, lookup):
    """Test the observed mean added full-suffix NLL independently at both lengths."""
    _keys(result, (*LENGTHS, "short_minus_full"))
    parent = lookup["effects"]["lookup"]
    _keys(parent["lengths"], LENGTHS)
    _keys(lookup["coverage"], LENGTHS)
    short, long = (
        _text_length(result[n], shared[n], parent["lengths"][n], lookup["coverage"][n])
        for n in LENGTHS
    )
    diff = "short_minus_full"
    _keys(result[diff], ("cells", "contrasts"))
    identified = all(not p["ambiguous_documents"] for p in parent["lengths"].values())
    shift = _text_metric(
        result[diff], shared[diff], parent[diff], shift=True, identified=identified
    )
    for name in CELLS:
        _close(shift[name][0], short[name][0] - long[name][0])
    if not result["16384"]["accepted_blocks"]:
        _equal(shift[PRIMARY], short[PRIMARY])
    if not result["4096"]["accepted_blocks"]:
        _equal(shift[PRIMARY], _reverse(long[PRIMARY]))
    return short[PRIMARY][0] <= 0.001 and long[PRIMARY][0] <= 0.001
