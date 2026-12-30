"""Four matched whole-query outcomes. Work only with authenticated parent scores."""

import math

import numpy as np

from chain_dev import language
from confirmation_training.binding import bind
from content_reader import panel
from data import check
from evaluation import linked
from route_switch import generation as baseline
from shared_dev import summary

from . import decisions

CELLS = ("lexical_neural", "joint", "local", "singleton")
PAIRS = {f"{b}_minus_{a}": (i, j) for j, b in enumerate(CELLS) for i, a in enumerate(CELLS[:j])}
PRIMARY = "singleton_minus_joint"
EFFECTS = {
    name: tuple(int(k == j) - int(k == i) for k in range(4)) for name, (i, j) in PAIRS.items()
}
_estimate = bind(summary.estimate, CELLS=CELLS, EFFECTS=EFFECTS)
_answers = bind(summary.answer_group, estimate=_estimate)


def pair(a, b, d):
    check(
        type(d) is decisions.Choice
        and type(a["tokens"]) is int
        and type(b["tokens"]) is int
        and a["tokens"] == b["tokens"] in (3, 4),
        "unpaired question",
    )
    observed = (a["native"], a["mixed"], b["mixed"])
    for v in observed:
        check(
            all(type(v[k]) is int and v[k] in (0, 1) for k in ("exact", "first"))
            and type(v["causal_nll"]) is float
            and math.isfinite(v["causal_nll"])
            and v["causal_nll"] >= 0,
            "invalid paired outcome",
        )
    lexical, joint, local, singleton = (observed[j] for j in d.codes())
    return (
        dict(native=lexical, mixed=joint, tokens=a["tokens"], choice=d),
        dict(native=local, mixed=singleton, tokens=a["tokens"]),
    )


def _counts(rows, net):
    def values(q, field):
        return np.array(baseline._values(q, field), dtype=np.int64)

    exact = np.stack(
        [values(q[:2], "exact") - (values(q[2:], "exact") if net else 0) for q in rows]
    )
    result = dict(net=net, total=exact.sum(0).tolist())
    if not net:
        result["actions"] = decisions.counts([q[0]["choice"] for q in rows])
        result["first"] = np.stack([values(q, "first") for q in rows]).sum(0).tolist()
        result["answer_tokens"] = sum(q[0]["tokens"] for q in rows)
    change = {}
    for k, (i, j) in PAIRS.items():
        diff = exact[:, j] - exact[:, i]
        entry = dict(
            wins=int((diff > 0).sum()), losses=int((diff < 0).sum()), ties=int((diff == 0).sum())
        )
        if net:
            entry.update(double_wins=int((diff == 2).sum()), double_losses=int((diff == -2).sum()))
        change[k] = entry
    result["changes"] = change
    return result


def _group(strata, draws, *, net=False):
    result = _answers(strata, draws=draws, net=net)
    rows = [q for group in strata for doc in group for q in doc]
    counts = _counts(rows, net)
    primary = result["metrics"]["net_exact" if net else "exact"]
    check(
        all(
            math.isclose(primary["cells"][k]["estimate"], count / len(rows), abs_tol=1e-15)
            for k, count in zip(CELLS, counts["total"], strict=True)
        ),
        "different exact counts",
    )
    return dict(**result, counts=counts)


def _linked(groups):
    order = list(groups)
    draws = summary.weights(8, 4).reshape(10_000, 8, 4)

    def selected(language=None, task=None, first=False):
        indices = [
            i for i, (d, t) in enumerate(order) if language in (None, d) and task in (None, t)
        ]
        data = [groups[order[i]] for i in indices]
        if first:
            data = [[[doc[0]] for doc in group] for group in data]
        return _group(data, draws[:, indices, :].reshape(10_000, -1))

    report = dict(
        overall=selected(),
        first_query=selected(first=True),
        tasks={t: selected(task=t) for t in linked.TASKS},
        domains={d: selected(d) for d in linked.LANGUAGES},
    )
    return report, {d: {t: selected(d, t) for t in linked.TASKS} for d in linked.LANGUAGES}


def _single(groups):
    draws = summary.weights(2, 20).reshape(10_000, 2, 20)

    def selected(condition, language=None):
        net = condition == "net"
        keys = ("original", "removed") if net else (condition,)
        data = []
        ids = []
        for i, d in enumerate(linked.LANGUAGES):
            if language in (None, d):
                ids.append(i)
                data.append([[tuple(row for k in keys for row in trial[k])] for trial in groups[d]])
        return _group(data, draws[:, ids, :].reshape(10_000, -1), net=net)

    report = {k: selected(k) for k in panel.CONDITIONS}
    report["net"] = selected("net")
    report["net_by_language"] = {d: selected("net", d) for d in linked.LANGUAGES}
    return report, {d: {k: selected(k, d) for k in panel.CONDITIONS} for d in linked.LANGUAGES}


def independent(native, flags):
    """Work on the original lexical pair and raw outcomes. The protected terms cancel."""
    changes = {d: [] for d in linked.LANGUAGES}
    for i, case in enumerate(native["single"]):
        delta = 0
        for sign, name in ((1, "original"), (-1, "removed")):
            mark = flags[512 + 6 * i + panel.CONDITIONS.index(name)]
            if not mark.joint and mark.singleton:
                x = case["scores"][name]
                delta += sign * (x["mixed"]["exact"] - x["native"]["exact"])
        changes[case["identity"]["domain"]].append(delta)
    rng = np.random.Generator(np.random.PCG64(20261229))
    draws = np.zeros(10_000, np.int64)
    for delta in changes.values():
        check(len(delta) == 20, "invalid case count")
        draws += np.asarray(delta)[rng.integers(0, 20, (10_000, 20))].sum(1)
    return dict(
        estimate=sum(map(sum, changes.values())) / 40,
        ci95=np.quantile(draws / 40, [0.025, 0.975], method="linear").tolist(),
    )


def apply(native, protected, flags):
    check(
        type(flags) is list
        and len(flags) == 752
        and len(native["linked"]) == len(protected["linked"]) == 32
        and len(native["single"]) == len(protected["single"]) == 40
        and language.DRAWS == 10000
        and language.SEED == 20261229
        and len(panel.CONDITIONS) == 6,
        "different sample or draws",
    )
    groups = {(d, t): [] for d in linked.LANGUAGES for t in linked.TASKS}
    stream = iter(flags)
    for x, y in zip(native["linked"], protected["linked"], strict=True):
        key = x["domain"], x["task"]
        check(
            key in groups
            and len(x["answers"]) == len(y["answers"]) == 16
            and {k: v for k, v in x.items() if k != "answers"}
            == {k: v for k, v in y.items() if k != "answers"},
            "unpaired document",
        )
        groups[key].append(
            [pair(a, b, next(stream)) for a, b in zip(x["answers"], y["answers"], strict=True)]
        )
    keys = {d: [] for d in linked.LANGUAGES}
    for x, y in zip(native["single"], protected["single"], strict=True):
        name = x["identity"]["domain"]
        check(
            x["identity"] == y["identity"]
            and name in keys
            and set(x["scores"]) == set(y["scores"]) == set(panel.CONDITIONS)
            and all(v["tokens"] == 4 for v in x["scores"].values()),
            "unpaired key",
        )
        keys[name].append(
            {k: pair(x["scores"][k], y["scores"][k], next(stream)) for k in panel.CONDITIONS}
        )
    check(
        all(len(g) == 4 for g in groups.values())
        and all(len(g) == 20 for g in keys.values())
        and next(stream, None) is None,
        "wrong population",
    )
    links, by_task = _linked(groups)
    single, by_language = _single(keys)
    direct = independent(native, flags)
    value = single["net"]["metrics"]["net_exact"]["contrasts"][PRIMARY]
    check(
        abs(direct["estimate"] - value["estimate"]) <= 1e-14
        and all(abs(a - b) <= 1e-14 for a, b in zip(direct["ci95"], value["ci95"], strict=True)),
        "different primary resampling",
    )
    passed = (
        value["ci95"][0] > 0
        and all(
            e["metrics"]["net_exact"]["contrasts"][PRIMARY]["estimate"] > 0
            for e in single["net_by_language"].values()
        )
        and links["overall"]["metrics"]["exact"]["contrasts"][PRIMARY]["estimate"] >= 0
    )
    return dict(
        column_order=list(CELLS),
        linked=links,
        single=single,
        strata=dict(linked=by_task, single=by_language),
        actions=dict(linked=decisions.counts(flags[:512]), single=decisions.counts(flags[512:])),
        independent_net=direct,
        generation_component_passed=passed,
    )
