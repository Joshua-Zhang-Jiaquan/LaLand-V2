"""Verify the live study's two distinct 16K panels and both intermediate 131K checks."""

import json
from itertools import accumulate
from math import isfinite

from confirmation import stages
from cycle_four import campaign, layout
from data import check, read
from evaluation import development as dev
from evaluation.long_context import digest, is_hash

ENDS = stages.EXPECTED_ENDS
STOPS = (128, *ENDS)
TOKENS = (0, *accumulate(campaign.POSITIONS))


def _file(out, name):
    path = out / name
    check(path.is_file() and not path.is_symlink(), f"missing or redirected {name}")
    return path


def _credited(out, through):
    """Check the requested prefix and ignore any later in-flight update."""
    with _file(out, "training.jsonl").open() as log:
        for step in range(1, through + 1):
            line = log.readline()
            check(line.endswith("\n"), "truncated training history")
            row = json.loads(line)
            check(
                row["step"] == step and row["tokens"] == TOKENS[step],
                "wrong data cursor",
            )
            if step == 128 or step in ENDS:
                yield step, row


def _require_ar(report):
    check(
        report["decoder"] == "ar"
        and report["region_metric"] == "shortlist_induced_top4"
        and "family" not in report
        and report["retrieve"] is True
        and report["world"] == 8,
        "wrong cycle-four evaluation",
    )


def _original(report, width, seen):
    _require_ar(report)
    stages._reconstruct(report, width)
    # Original-panel text, stream suffixes and repeated probes have fixed identities.
    if width > 16384:
        tails = [(r["domain"], r["id"], r["suffix"], r["bytes"]) for r in report["constructed"]]
        check(seen.setdefault("stream", tails) == tails, "changed stream suffixes")
    probes = [(r["domain"], r["id"], r["source"], r["gap"]) for r in report["trials"]]
    streams = [r["source"] for r in report["constructed"]]
    check(
        seen.setdefault(width, (probes, streams)) == (probes, streams),
        "changed repeated probes",
    )


def audit(out, through, *, ticket, expected, parent=None):
    """Consume one prefix of development records. Return aggregates and a chain pin only."""
    check(
        type(through) is int
        and through in STOPS
        and (parent is None if through == 128 else is_hash(parent)),
        "expected stage endpoint and preceding audit pin",
    )
    check(
        is_hash(expected)
        and digest(ticket) == expected
        and ticket["version"] == campaign.VERSION
        and ticket["panel"] == layout.PANEL
        and all(is_hash(ticket[k]) for k in ("cases", "release", "source")),
        "wrong registration",
    )
    recipes = {campaign.design(arm)["id"]: arm for arm in campaign.ROSTER}
    check(out.name in recipes, "unregistered run")
    recipe = campaign.Recipe(**campaign.design(recipes[out.name], 120))
    check(
        ticket["recipes"][recipe.id] == digest(recipe.__dict__)
        and ticket["attempts"][recipe.id] == "001",
        "expected the initial hardware ticket for this arm",
    )
    pin = digest((expected, recipe.id, stages.schedule_id()))
    summaries = []
    refs, seen = [], {}
    for step, row in _credited(out, through):
        if step == through and step != 128:
            check(parent == pin, "prior gate evidence changed")
        report = read(_file(out, f"dev-{step}.json"))
        meta = read(_file(out, f"step-{step:06d}.json"))
        check(
            meta["step"] == step
            and meta["tokens"] == row["tokens"]
            and meta["recipe"] == recipe.fixed()
            and meta["seed"] == recipe.seed
            and meta["world"] == 8
            and meta["source"] == ticket["source"]
            and meta["release_sha256"] == ticket["release"]
            and is_hash(meta["sha256"])
            and row["dev_metric"] == "causal"
            and row["dev"] == report["causal"]
            and 0 < row["hours"] == report["hours"] == meta["hours"]
            and isfinite(row["hours"]),
            "unlinked development checkpoint",
        )
        pin = digest((pin, row, report, meta))
        if step <= ENDS[0]:
            _require_ar(report)
            check(layout.cases(report) == ticket["cases"], "changed fresh panel")
            layout.summary(report)
            if step == 128:
                check(not meta.get("blocked"), "unexpected initial hold")
                first = report
                continue

        index = ENDS.index(step)
        width = stages.CAPS[index]
        if index == 0:
            passed = layout.gate(report, first)
            anchor = read(_file(out, "canonical-8834.json"))
            check(
                report["canonical_sha256"] == digest(anchor),
                "wrong original panel anchor",
            )
            _original(anchor, width, seen)
            refs.append(anchor)
        else:
            _original(report, width, seen)
            passed = all(dev.gate(report, r) for r in refs)

        extra_name = f"gate-131072-{step}.json"
        probe_passed = None
        if index in (1, 3) and passed:
            probe = read(_file(out, extra_name))
            _original(probe, 131072, seen)
            probe_passed = all(dev.gate(probe, r) for r in refs)
            pin = digest((pin, probe))
        else:
            check(not (out / extra_name).exists(), "unexpected 131K probe")
        if index:
            refs.append(report)
        ok = passed and probe_passed is not False
        check(
            report["promotion"] is ok
            and (not meta.get("blocked") if ok else meta.get("blocked") == step),
            "saved decision disagrees with development replay",
        )
        check(ok or step == through, "continued past a failed development gate")
        summaries.append(
            dict(
                step=step,
                width=width,
                primary=passed,
                probe_131072=probe_passed,
                passed=ok,
            )
        )
    return dict(
        arm=recipe.arm,
        gates=summaries,
        through=through,
        passed=summaries[-1]["passed"] if summaries else None,
        chain=pin,
    )
