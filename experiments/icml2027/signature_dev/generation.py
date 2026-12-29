"""Evaluate exact full-block decisions on already generated paired development records."""

from collections import Counter
from hashlib import sha256
import math

from content_reader import panel
from confirmation_training.binding import bind
from data import check
from evaluation import linked
from shared_dev import summary
from .decisions import coverage

CELLS = ("neural", "always", "affine", "lookup")
CONTRASTS = {
    "affine_minus_neural": (-1, 0, 1, 0),
    "affine_minus_always": (0, -1, 1, 0),
    "lookup_minus_neural": (-1, 0, 0, 1),
    "lookup_minus_always": (0, -1, 0, 1),
    "lookup_minus_affine": (0, 0, -1, 1),
}
_estimate = bind(summary.estimate, CELLS=CELLS, EFFECTS=CONTRASTS)
_group = bind(summary.answer_group, estimate=_estimate)
panels = bind(summary.panels, answer_group=_group)


def switched(q, flag, counts):
    """Select the whole recorded outcome. Do not splice individual reveal steps."""
    neural, always = q["native"], q["mixed"]
    affine = always if flag.affine else neural
    lookup = always if flag.lookup else neural
    check(
        type(flag.affine) is type(flag.lookup) is bool
        and (flag.eligible or not (flag.affine or flag.lookup))
        and (flag.seen or not flag.lookup),
        "invalid activation",
    )
    scores = dict(neural=neural, always=always, affine=affine, lookup=lookup)
    out = dict(queries=1)
    for name, x in scores.items():
        out[name + "_exact"] = x["exact"]
    for key in CONTRASTS:
        left, right = key.split("_minus_")
        change = scores[left]["exact"] - scores[right]["exact"]
        out[key + "_wins"] = int(change > 0)
        out[key + "_losses"] = int(change < 0)
    for name in CELLS[2:]:
        use = getattr(flag, name)
        out[name] = int(use)
        out[name + "_correct_address"] = int(use and q["addressed"])
        out[name + "_wrong_address"] = int(use and not q["addressed"])
    for count in counts:
        count.update(out)
    return dict(native=affine, mixed=lookup, tokens=q["tokens"])


def compact(stats):
    return dict(
        affine=stats["affine"],
        lookup=stats["lookup"],
        affine_exact=stats["affine_exact"],
        lookup_exact=stats["lookup_exact"],
        wins=stats["lookup_minus_affine_wins"],
        losses=stats["lookup_minus_affine_losses"],
    )


def apply(protected, decisions):
    check(len(decisions) == 752, "wrong generation switch count")
    events = iter(decisions)
    groups = dict(linked=Counter(), single=Counter())
    tasks = {k: Counter() for k in linked.TASKS}
    conditions = {k: Counter() for k in panel.CONDITIONS}
    switched_data = dict(linked=[], single=[])
    for doc in protected["linked"]:
        totals = [groups["linked"], tasks[doc["task"]]]
        answers = [switched(item, next(events), totals) for item in doc["answers"]]
        switched_data["linked"].append(dict(doc, answers=answers))
    for trial in protected["single"]:
        scores = {
            k: switched(trial["scores"][k], next(events), [groups["single"], conditions[k]])
            for k in panel.CONDITIONS
        }
        switched_data["single"].append(dict(identity=trial["identity"], scores=scores))
    check(
        next(events, None) is None
        and groups["linked"]["queries"] == 512
        and groups["single"]["queries"] == 240
        and all(c["queries"] == 128 for c in tasks.values())
        and all(c["queries"] == 40 for c in conditions.values()),
        "wrong paired population",
    )
    links, keys = panels(protected, switched_data)
    result = dict(
        linked=links,
        single=keys,
        totals=groups,
        tasks=tasks,
        conditions=conditions,
        coverage=dict(linked=coverage(decisions[:512]), single=coverage(decisions[512:])),
    )
    return result


def verify(report, decisions, independent):
    """The digest stays private. Release only aggregate margins and intervals."""
    chosen = bytes(int(t.affine) + 2 * int(t.lookup) for t in decisions)
    primary = report["linked"]["overall"]["metrics"]["exact"]["contrasts"]["lookup_minus_affine"]
    check(
        sha256(chosen).hexdigest() == independent["switch_sha256"]
        and all(compact(report["totals"][k]) == independent[k] for k in ("linked", "single"))
        and math.isclose(primary["estimate"], independent["estimate"], rel_tol=0, abs_tol=1e-12)
        and all(
            math.isclose(x, y, rel_tol=0, abs_tol=1e-12)
            for x, y in zip(primary["ci95"], independent["ci95"], strict=True)
        ),
        "independent switch, margin or interval mismatch",
    )
