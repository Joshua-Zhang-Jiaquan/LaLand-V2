"""One whole-query switch on authenticated, paired development scores.

Only precomputed decisions from clean prefixes are inputs to selection. Reports
contain aggregate margins and document-resampled intervals. Individual prompts,
scores, decisions and signature keys stay private.
"""

import math

import numpy as np
from chain_dev import language
from confirmation_training.binding import bind
from content_reader import panel
from data import check
from evaluation import linked
from shared_dev import summary
from signature_dev.decisions import Decision
from signature_gate import core

CELLS = ("lexical_neural", "always", "lookup", "joint")
CONTRASTS = {
    f"{left}_minus_{right}": tuple(int(x == left) - int(x == right) for x in CELLS)
    for i, left in enumerate(CELLS)
    for right in CELLS[:i]
}
PRIMARY = "joint_minus_lexical_neural"
_estimate = bind(summary.estimate, CELLS=CELLS, EFFECTS=CONTRASTS)
_answers = bind(summary.answer_group, estimate=_estimate)


def _pair(a, b, decision):
    """Pack the four cells in the shared scorer's two-by-two order."""
    check(
        type(decision) is Decision
        and type(decision.key) is bytes
        and core.vector(decision.key) == decision.key
        and all(
            type(v) is bool
            for v in (decision.eligible, decision.seen, decision.affine, decision.lookup)
        )
        and (decision.eligible or not (decision.seen or decision.affine))
        and (decision.seen or not decision.lookup),
        "invalid lookup decision",
    )
    n = a["tokens"]
    check(
        type(n) is type(b["tokens"]) is int
        and n == b["tokens"]
        and n in (3, 4)
        and type(b["addressed"]) is int
        and b["addressed"] in (0, 1),
        "unpaired answer width or address",
    )
    lexical, always = a["native"], b["mixed"]
    lookup = always if decision.lookup else b["native"]
    joint = always if decision.lookup else lexical
    for score in (lexical, always, b["native"]):
        check(
            all(type(score[k]) is int and score[k] in (0, 1) for k in ("exact", "first"))
            and type(score["causal_nll"]) in (float, int)
            and math.isfinite(score["causal_nll"])
            and score["causal_nll"] >= 0,
            "invalid answer outcome",
        )
    return (
        dict(native=lexical, mixed=always, tokens=n, choice=decision, addressed=b["addressed"]),
        dict(native=lookup, mixed=joint, tokens=n),
    )


def _values(pair, field):
    return tuple(row[mode][field] for row in pair for mode in ("native", "mixed"))


def _counts(rows, *, net=False):
    """A net change can be two points on a single original/removed pair."""
    n = len(rows)
    out = dict(queries=n)
    if net:
        exact = [
            tuple(
                x - y for x, y in zip(_values(q[:2], "exact"), _values(q[2:], "exact"), strict=True)
            )
            for q in rows
        ]
    else:
        exact = [_values(q, "exact") for q in rows]
        flags = [q[0]["choice"] for q in rows]
        accepted = sum(d.lookup for d in flags)
        correct = sum(q[0]["addressed"] for q in rows if q[0]["choice"].lookup)
        out.update(
            answer_tokens=sum(q[0]["tokens"] for q in rows),
            eligible=sum(d.eligible for d in flags),
            seen_eligible=sum(d.seen for d in flags),
            accepted=accepted,
            declined=n - accepted,
            acceptance_rate=accepted / n,
            distinct_accepted=len({d.key for d in flags if d.lookup}),
            accepted_correct_address=correct,
            accepted_wrong_address=accepted - correct,
            accepted_address_accuracy=correct / accepted if accepted else None,
        )
        first = [_values(q, "first") for q in rows]
        for j, name in enumerate(CELLS):
            out[name + "_first"] = sum(z[j] for z in first)
    for j, name in enumerate(CELLS):
        out[name + ("_net_exact" if net else "_exact")] = sum(z[j] for z in exact)
    for name, coeff in CONTRASTS.items():
        left, right = coeff.index(1), coeff.index(-1)
        diffs = [z[left] - z[right] for z in exact]
        wins, losses = sum(x > 0 for x in diffs), sum(x < 0 for x in diffs)
        out[name + "_wins"] = wins
        out[name + "_losses"] = losses
        out[name + "_ties"] = n - wins - losses
        out[name + "_win_rate"] = wins / n
        out[name + "_loss_rate"] = losses / n
        if net:
            out[name + "_double_wins"] = diffs.count(2)
            out[name + "_double_losses"] = diffs.count(-2)
    return out


def _group(strata, draws, *, net=False):
    result = _answers(strata, draws=draws, net=net)
    rows = [q for group in strata for doc in group for q in doc]
    counts = _counts(rows, net=net)
    if not net:
        result["answer_tokens"] = counts["answer_tokens"]
    result["counts"] = counts
    return result


def _linked(groups):
    """Slice the common eight-stratum draws for every marginal and crossed view."""
    keys = list(groups)
    draws = summary.weights(8, 4).reshape(language.DRAWS, 8, 4)

    def subset(domain=None, task=None, *, first=False):
        ids = [i for i, (d, t) in enumerate(keys) if domain in (None, d) and task in (None, t)]
        strata = [groups[keys[i]] for i in ids]
        if first:
            strata = [[[doc[0]] for doc in group] for group in strata]
        return _group(strata, draws[:, ids, :].reshape(language.DRAWS, -1))

    link = dict(
        overall=subset(),
        first_query=subset(first=True),
        tasks={t: subset(task=t) for t in linked.TASKS},
        domains={d: subset(domain=d) for d in linked.LANGUAGES},
    )
    strata = {d: {t: subset(d, t) for t in linked.TASKS} for d in linked.LANGUAGES}
    return link, strata


def _single(groups):
    draws = summary.weights(2, 20).reshape(language.DRAWS, 2, 20)

    def subset(name, domain=None):
        net = name == "net"
        names = ("original", "removed") if net else (name,)
        ids = [i for i, d in enumerate(linked.LANGUAGES) if domain in (None, d)]
        strata = []
        for i in ids:
            trials = groups[linked.LANGUAGES[i]]
            strata.append([[tuple(q for k in names for q in trial[k])] for trial in trials])
        return _group(strata, draws[:, ids, :].reshape(language.DRAWS, -1), net=net)

    single = {k: subset(k) for k in panel.CONDITIONS}
    single["net"] = subset("net")
    single["net_by_language"] = {d: subset("net", d) for d in linked.LANGUAGES}
    strata = {d: {k: subset(k, d) for k in panel.CONDITIONS} for d in linked.LANGUAGES}
    return single, strata


def _direct(native, protected, decisions):
    """Independently draw raw document differences without weights or repacked scores."""
    strata = {(d, t): [] for d in linked.LANGUAGES for t in linked.TASKS}
    wins = losses = accepted = 0
    for i, doc in enumerate(native["linked"]):
        delta = 0
        for j, answer in enumerate(doc["answers"]):
            if decisions[16 * i + j].lookup:
                accepted += 1
                b = protected["linked"][i]["answers"][j]
                change = b["mixed"]["exact"] - answer["native"]["exact"]
                wins += int(change > 0)
                losses += int(change < 0)
                delta += change
        strata[doc["domain"], doc["task"]].append(delta)
    rng = np.random.Generator(np.random.PCG64(20261229))
    sample = np.zeros(10000, dtype=np.int64)
    for deltas in strata.values():
        picks = rng.integers(0, 4, size=(10000, 4))
        sample += np.asarray(deltas)[picks].sum(axis=1)
    return dict(
        documents=32,
        queries=512,
        draws=10000,
        seed=20261229,
        accepted=accepted,
        wins=wins,
        losses=losses,
        estimate=sum(sum(rows) for rows in strata.values()) / 512,
        ci95=np.quantile(sample / 512, [0.025, 0.975], method="linear").tolist(),
    )


def _verify(overall, direct):
    primary = overall["metrics"]["exact"]["contrasts"][PRIMARY]
    counts = overall["counts"]
    check(
        direct["documents"] == overall["documents"]
        and direct["queries"] == overall["queries"]
        and direct["draws"] == language.DRAWS
        and direct["seed"] == language.SEED
        and direct["accepted"] == counts["accepted"]
        and direct["wins"] == counts[PRIMARY + "_wins"]
        and direct["losses"] == counts[PRIMARY + "_losses"]
        and direct["estimate"] == primary["estimate"]
        and all(
            math.isclose(x, y, rel_tol=0, abs_tol=1e-12)
            for x, y in zip(primary["ci95"], direct["ci95"], strict=True)
        ),
        "independent linked comparison failed",
    )


def apply(native, protected, decisions):
    """Use the validated shared development packet order for all 752 decisions."""
    check(
        language.SEED == 20261229
        and language.DRAWS == 10000
        and type(decisions) is list
        and len(decisions) == 752
        and len(native["linked"]) == len(protected["linked"]) == 32
        and len(native["single"]) == len(protected["single"]) == 40,
        "wrong resampling policy or generation population",
    )
    stream = iter(decisions)
    groups = {(d, t): [] for d in linked.LANGUAGES for t in linked.TASKS}
    for a, b in zip(native["linked"], protected["linked"], strict=True):
        key = a["domain"], a["task"]
        check(
            key in groups
            and {k: v for k, v in a.items() if k != "answers"}
            == {k: v for k, v in b.items() if k != "answers"}
            and len(a["answers"]) == len(b["answers"]) == 16,
            "unpaired linked document",
        )
        groups[key].append(
            [_pair(x, y, next(stream)) for x, y in zip(a["answers"], b["answers"], strict=True)]
        )
    trials = {d: [] for d in linked.LANGUAGES}
    for a, b in zip(native["single"], protected["single"], strict=True):
        domain = a["identity"]["domain"]
        check(
            domain in trials
            and a["identity"] == b["identity"]
            and set(a["scores"]) == set(b["scores"]) == set(panel.CONDITIONS)
            and all(a["scores"][k]["tokens"] == 4 for k in panel.CONDITIONS),
            "unpaired single-key trial",
        )
        trials[domain].append(
            {k: _pair(a["scores"][k], b["scores"][k], next(stream)) for k in panel.CONDITIONS}
        )
    check(
        next(stream, None) is None
        and all(len(g) == 4 for g in groups.values())
        and all(len(g) == 20 for g in trials.values()),
        "wrong document strata",
    )
    link, linked_cuts = _linked(groups)
    direct = _direct(native, protected, decisions)
    _verify(link["overall"], direct)
    single, single_cuts = _single(trials)
    presentations = [
        trial[k] for group in trials.values() for trial in group for k in panel.CONDITIONS
    ]
    return dict(
        linked=link,
        single=single,
        strata=dict(linked=linked_cuts, single=single_cuts),
        totals=dict(
            linked=dict(documents=32, **link["overall"]["counts"]),
            single=dict(documents=40, **_counts(presentations)),
        ),
        reproduction=direct,
    )
