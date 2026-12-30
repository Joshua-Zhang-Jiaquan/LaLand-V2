"""Replay the reviewed nomination without reevaluating or rescoring any case."""

import hashlib
from pathlib import Path

from analysis_dev import screens
from campaign import matrix
from data import check
from evaluation.long_context import digest, is_hash
from finalist_dev import bridge, development, records, reports
from nomination import clock, linear, monitor, register
from ops import controller as ops
from training import audit, config


def file(path):
    check(path.is_file() and path.resolve() == path, "missing or redirected input")
    return path


def load(path):
    return records._json(file(path).read_bytes())


def pinned(root, expected):
    check(is_hash(expected), "independent digest required")
    item = load(root / (expected + ".json"))
    check(digest(item) == expected, "reviewed bytes changed")
    return item


def source():
    """Bind admission, cap checks and optimizer replay in addition to the nomination IDs."""
    root = Path(__file__).resolve().parent.parent
    return digest(
        {
            str(p.relative_to(root)): ops.digest(p)
            for package in (
                "phase_c_intake",
                "dispatch_guard",
                "nomination",
                "ops",
                "training",
                "long_training",
                "confirmation_training",
            )
            for p in (root / package).glob("*.py")
        }
    )


def _ranking_row(screen, recipe, preview):
    """Replay each completed screen, including arms outside the proposed shortlist."""
    name = recipe["id"]
    record = load(register.PUBLIC / "screens" / (name + ".json"))
    check(
        digest(record) == screen["aggregate"]
        and digest(record["recipe"]) == digest(recipe)
        and record["checkpoint"] == screen["checkpoint"]
        and record["source"] == screen["source"]
        and record["receipt"]["commit"] == screen["commit"]
        and record["receipt"]["release"] == screen["release"]
        and record["status"] == "complete"
        and record["step"] == record["intervals"][-1]["last"] == 512
        and len(record["profiles"]) == 1,
        "changed nomination report",
    )
    profile = record["profiles"][0]
    qualify = reports._qualification
    if name == linear.NAME:
        check("mass_audit" not in profile["cost"], "unexpected S16 subtraction audit")
        qualify = linear._qualification
    arch = recipe["architecture"]
    score = development.scores(
        record["intervals"][-1]["development"],
        family=arch.get("family"),
        decoder=arch["decoder"],
        training=True,
    )
    check(
        digest(score) == digest(screen["score"])
        and digest({k: profile[k] for k in ("profile", "replay", "cost")}) == screen["profile"]
        and screen["rounds"] == arch.get("rounds", 1)
        and screen["qualified"] is qualify(profile, recipe),
        "changed nomination score or qualification",
    )
    # Recreate the original domain order before summing. JSON key sorting can change rounding.
    row = register.result(dict(screen, score=score), record)
    check(
        row.keys() <= preview.keys() and digest(row) == digest({k: preview[k] for k in row}),
        "changed nomination ranking inputs",
    )
    return row


def campaign(proposal, approval, shortlist, name, releases):
    check(
        digest(proposal) == approval
        and proposal["commitment"] == shortlist
        and proposal["operator_review_required"] is True
        and proposal["pins"] == monitor.retention(None, []),
        "reviewed proposal required",
    )
    lock, report = proposal["shortlist"], proposal["preview"]
    bridge._lock(lock, shortlist)
    screen = monitor.verify(lock, shortlist, name)
    decision, catalog = register.register(register.PUBLIC)
    legacy = register.legacy(register.PUBLIC, decision)
    expected = {}
    for label, arch in catalog.items():
        spec = matrix.experiment(label, arch, screens.SUBJECT)
        expected[spec["id"]] = (label, arch, spec)
    roster = lock["screens"]
    check(
        set(roster) == legacy.keys() | expected.keys()
        and all(roster[k] == v for k, v in legacy.items())
        and report["version"] == register.VERSION
        and report["implementation"] == register.source()
        and report["split"] == "development"
        and report["prior_objectives"] == 6
        and report["matched_cost"] is report["selection_ready"] is False
        and report["waiting"] == []
        and report["order"] == reports.order_id(releases)
        and report["inventory"] == config.INVENTORY
        and report["workload"] == lock["serving_workload"],
        "incomplete or changed development register",
    )
    items = {r["name"]: r for r in report["results"]}
    check(
        len(items) == len(report["results"]) and items.keys() <= expected.keys(),
        "duplicate or unknown nomination result",
    )
    eligible = {k: roster[k] for k in items}
    other = {k: v for k, v in roster.items() if k not in items}
    check(
        digest(eligible) == report["screen_commitments"]
        and digest(other) == report["other_commitments"]
        and {k: v["status"] for k, v in other.items()} == report["other"]
        and all(
            v["status"] in ("failed", "held")
            and not (register.PUBLIC / "screens" / (k + ".json")).exists()
            for k, v in other.items()
            if k not in legacy
        ),
        "changed ranking or screen commitments",
    )
    ranking = []
    for k, s in eligible.items():
        label, arch, spec = expected[k]
        recipe = config.Recipe(**spec["config"]).fixed()
        check(
            (s["commit"], s["release"]) == screens.screen_origin(label, arch)
            and s["source"] == screens.TRAINERS[recipe["model"]]
            and s["recipe"] == digest(recipe)
            and s["variant"] == reports.variant(recipe)
            and s["order"] == report["order"],
            "changed campaign arm",
        )
        ranking.append(_ranking_row(s, recipe, items[k]))
    paths, chosen = register.order(ranking)
    register.readiness(report["waiting"], paths)
    check(
        chosen == lock["finalists"] and paths == report["language_order"],
        "changed ranking or screen commitments",
    )
    forecast = clock.target({k: items[k]["rate_estimates"] for k in chosen})
    rebuilt = bridge.shortlist(
        eligible,
        chosen,
        lock["manifest"],
        target_hours=forecast["target_hours"],
        tolerance=clock.TOLERANCE,
        other=other,
    )
    check(
        digest(forecast) == digest(proposal["clock"])
        and digest(rebuilt) == shortlist
        and digest(proposal["specs"]) == digest({k: matrix.extend(expected[k][2]) for k in chosen}),
        "changed matched clock or continuation recipe",
    )
    return screen, items[name], expected[name][2]


def snapshot(private, screen, releases, spec):
    name = spec["id"]
    folder = private / "results" / name
    record = load(private / "screen/reports" / (name + ".json"))
    teacher = audit.receipt(private / "results/obj-a1r1-s42", 128) if spec.get("teacher") else None
    # The retention audit hashes every payload, including this original screen.
    meta = load(folder / "step-000512.json")
    rebuilt = linear.snapshot(
        record, meta, releases, expected_report=screen["aggregate"], teacher=teacher
    )
    check(digest(rebuilt) == digest(screen), "changed original screen snapshot")
    return register.result(rebuilt, record), record["receipt"]["spec"]


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def history(folder, screen, summary, result, lock, shortlist):
    """Authenticate the original screen prefix and every committed extension exit."""
    train = file(folder / "training.jsonl").read_bytes()
    costs = file(folder / "cost.jsonl").read_bytes()
    trace = records.timeline(train, costs, expected_training=sha(train), expected_costs=sha(costs))
    rows = train.splitlines(keepends=True)
    events = costs.splitlines(keepends=True)
    prefix = {}
    known = set()
    for i, raw in enumerate(events):
        e = records._json(raw)
        if e["event"] == "exit":
            check(e["attempt"] not in known, "reused attempt identity")
            known.add(e["attempt"])
            step = e["step"]
            prefix[step] = dict(
                training_sha256=sha(b"".join(rows[:step])),
                costs_sha256=sha(b"".join(events[: i + 1])),
            )
            if step == 512:
                original = records.timeline(
                    b"".join(rows[:512]),
                    b"".join(events[: i + 1]),
                    expected_training=prefix[512]["training_sha256"],
                    expected_costs=prefix[512]["costs_sha256"],
                )
                result = dict(
                    result,
                    **prefix[512],
                    timeline_sha256=digest(original),
                    rate_estimates=clock.rate(screen, [records._json(r) for r in rows[:512]]),
                )
                check(digest(result) == digest(summary), "changed screen clocks or scores")
        elif e["step"] > 512:
            check(e["event"] in ("update", "checkpoint"), "unexpected replay after screen")
    check(
        512 in prefix
        and sum(step <= 512 for step in prefix) == screen["attempts"]
        and len(rows) == max(prefix),
        "incomplete continuation",
    )
    match = bridge.schedule(lock, expected=shortlist, name=screen["id"], clock=trace)
    check(
        match["eligible"]
        or (
            match["published"] is None
            and trace["exits"][str(len(rows))] + screen["teacher_hours"] < match["upper"]
        ),
        "first published checkpoint missed matched budget",
    )
    return trace, prefix, match
