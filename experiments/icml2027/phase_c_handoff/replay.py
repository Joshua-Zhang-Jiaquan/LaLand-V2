"""Reconcile receipts and measurements. Scores never modify the registered terminal endpoint."""

from data import check
from evaluate import DOMAINS
from evaluation.long_context import digest, is_hash
from finalist_dev import bridge, development
from finalist_worker import evidence as measured
from ops import controller as ops
from phase_c_intake import evidence as intake, review as r

from . import contract as c
from .operator import binding


def scheduler(private, pilot, op, template):
    spec = op["spec"]
    work = private / "ledger" / spec["id"] / "001"
    manifest = r.load(work / "manifest.json")
    closed = r.load(work / "closed.json")
    jid = r.load(work / "receipt.json")["job_id"]
    ms = closed["running_time_ms"]
    check(
        type(jid) is str
        and jid
        and closed["job_id"] == jid
        and closed["status"] == "job_succeeded"
        and type(ms) in (int, str)
        and str(ms).isdigit()
        and int(ms) > 0
        and r.file(work / "exit").read_text().split()[0] == "0",
        "unreconciled score allocation",
    )
    check(
        r.load(work / "spec.json") == spec
        and manifest["name"] == spec["id"] + "/001"
        and manifest["phase"] == "evaluate"
        and manifest["commit"] == op["commit"]
        and manifest["release"] == op["release"]
        and manifest["spec"] == ops.digest(work / "spec.json")
        and manifest["inputs"] == op["inputs"]
        and manifest["phase_c_handoff"] == binding(op)
        and type(manifest["before"]) is int
        and 0 <= manifest["before"] <= ops.CAP - 8
        and r.load(work / "request.json")
        == intake.request(template, private, pilot, work, spec, op),
        "changed score allocation lineage",
    )
    files = ["spec.json", "manifest.json", "request.json", "receipt.json", "closed.json", "exit"]
    return dict(
        ledger=digest({name: ops.digest(work / name) for name in files}),
        scheduler_running_time_ms=int(ms),
        scheduler_h100_hours=ops.hours(closed),
    )


def reconcile(original, observed, *, screen, checkpoint, observer):
    check(
        observed["observer"] == observer and observed["checkpoint"] == checkpoint,
        "unrelated terminal rescore",
    )
    fresh = observed["development"]
    for x, training in ((original, True), (fresh, False)):
        development.scores(x, family=screen["family"], decoder=screen["decoder"], training=training)
    check(
        all(
            original[k] == fresh[k]
            for k in ("protocol", "panel", "tokenizer", "span", "world", "decoder", "region_metric")
        ),
        "different terminal protocol",
    )
    delta = {"causal": fresh["causal"] - original["causal"]}
    counts = {}
    for d in DOMAINS:
        a, b = original["domains"][d], fresh["domains"][d]
        for span in ("long", "short"):
            delta[d + "_" + span] = b[span]["nll"] - a[span]["nll"]
        if d in DOMAINS[:2]:
            counts[d] = {k: b[k] - a[k] for k in ("exact", "removed", "net")}
    worst = max(map(abs, delta.values()))
    consistent = worst <= c.TOL and all(v == 0 for d in counts.values() for v in d.values())
    return dict(
        consistent=consistent,
        nll_delta=delta,
        max_abs_nll=worst,
        count_delta=counts,
        original=digest(original),
        rescore=digest(observed),
    )


def review_packet(private, pilot, template, op, lock, members, releases, *, receipt, expected):
    check(
        is_hash(receipt) and (expected is None or is_hash(expected)),
        "independent result pins required",
    )
    spec = op["spec"]
    allocation = scheduler(private, pilot, op, template)
    packet = measured.verify(
        ops.finalist_plan(private, spec),
        expected=spec["finalist_plan"],
        out=private / "results" / spec["id"],
        receipt=receipt,
    )
    index = packet["index"]
    # The worker interval excludes setup and teardown. Allow truncation to whole milliseconds.
    check(
        index["worker_seconds"] * 1000 <= allocation["scheduler_running_time_ms"] + 1,
        "worker interval exceeds the scheduler receipt",
    )
    check(
        set(packet["arms"]) == set(members)
        and all(row["cases"] == op["cases"] for row in index["entries"]),
        "different terminal cases or arm inventory",
    )
    checks = {}
    rows = dict(op["exceptions"])
    for name, member in members.items():
        record = packet["arms"][name]
        entry = member["entry"]
        checks[name] = reconcile(
            member["auto"],
            record["terminal_rescore"],
            screen=lock["screens"][name],
            checkpoint=entry["endpoint"]["checkpoint"],
            observer=lock["observer"],
        )
        rows[name] = dict(entry, serving=record["serving"])
        if entry["matched"]["step"] != c.END:
            check(
                record["rescore"]["checkpoint"] == entry["matched"]["sha256"]
                and record["rescore"]["observer"] == lock["observer"],
                "wrong cost rescore",
            )
            rows[name]["rescore"] = record["rescore"]
        else:
            check(
                "rescore" not in record and set(record["serving"]) == {"positions"},
                "duplicate terminal measurement",
            )
    okay = all(z["consistent"] for z in checks.values())
    result = dict(
        version=c.VERSION,
        split="development",
        dispatched=False,
        review_required=True,
        operation=digest(op),
        shortlist=op["shortlist"],
        receipt=receipt,
        consistent=okay,
        terminal=checks,
        tolerance=c.TOL,
        allocation=allocation,
        worker_index_sha256=digest(index),
        observed_h100_hours=index["observed_h100_hours"],
    )
    if not okay:
        return dict(result, status="hold_for_reconciliation")
    bridge_pin = bridge.evidence_id(op["shortlist"], rows)
    result["bridge_sha256"] = bridge_pin
    # The bridge input alone omits the scheduler bill and the independent terminal check.
    pin = digest(result)
    result.update(status="awaiting_independent_evidence_review", evidence_sha256=pin)
    if expected is not None:
        check(expected == pin, "different reviewed evidence")
        outcome = bridge.review(
            lock, rows, releases, expected=op["shortlist"], expected_evidence=bridge_pin
        )
        result.update(status="development_review_only", outcome=outcome)
    return result
