"""Offline verification of chronological paired controller bodies, audits and clocked receipts."""

from math import isclose

import state_measure as m
from state_profiles import _operators, _workers
from state_trace import _ranks, _LOSSES
from training import execution
from vocab_qualify.protocol import check, pin


def _repeat(a, b, report, *, probe):
    keys = "step checks" if probe else "step checks execution_canonical_sha256"
    m._fields(report, keys)
    check(
        type(report["step"]) is int and report["step"] == a["step"] == b["step"],
        "wrong replay address",
    )
    rows = report["checks"]
    check(
        type(rows) is list and len(rows) == m.WORLD and all(m._same(rows[0], x) for x in rows),
        "wrong rank coverage or disagreement",
    )
    if not probe:
        for r in rows:
            m._fields(r, "values max_abs loss_differences")
    diffs = {key: abs(a["scores"][key] - b["scores"][key]) for key in _LOSSES}
    check(
        all(isclose(a["scores"][k], b["scores"][k], rel_tol=0.002, abs_tol=1e-5) for k in _LOSSES)
        and m._same(rows[0]["loss_differences"], diffs),
        "changed scalar replay",
    )
    maximum = rows[0]["max_abs"]
    _ranks(
        rows if probe else [dict(x, exact=maximum == 0 and not any(diffs.values())) for x in rows],
        b["scores"],
    )
    # A sample digest covers both the numerical sample and clipped gradients.
    # Mismatched digests cannot identify which part changed.
    check(
        maximum == 0
        or all(x["sample"] != y["sample"] for x, y in zip(a["workers"], b["workers"], strict=True)),
        "equal samples with reported numerical drift",
    )
    return maximum


def _audit(plan, record, proof, parent_meta):
    body = {k: v for k, v in record.items() if k not in ("start_ns", "end_ns", "duration_ns")}
    m._fields(
        proof,
        "plan mode body_sha256 parent_meta_sha256 snapshot_meta restart trace_replay execution credited_positions discarded_positions",
    )
    spec = plan["identity"]["spec"]
    width, start = spec["width"], spec["start"]
    unit = width * 16
    p1, p2, c1, trace, c2 = body["events"][:5]
    meta = dict(
        kind="state-disposable-v1",
        mode=body["mode"],
        plan=body["plan"],
        parent=plan["identity"]["checkpoint"],
        step=c1["step"],
        tokens=c1["tokens"],
        credit=m.digest(c1),
    )
    check(
        proof["mode"] == body["mode"]
        and proof["plan"] == body["plan"]
        and proof["body_sha256"] == m.digest(body)
        and proof["parent_meta_sha256"] == parent_meta
        and m._same(proof["snapshot_meta"], meta)
        and m._same(
            [proof["credited_positions"], proof["discarded_positions"]], [120 * unit, 3 * unit]
        ),
        "misbound worker receipt or first credit",
    )
    restart = proof["restart"]
    checks = restart["updates"]
    check(
        type(checks) is list
        and len(checks) == 2
        and m._same(
            restart,
            dict(
                start=start,
                world=m.WORLD,
                bucket_cap_mb=64,
                discarded_positions=2 * unit,
                credited_positions=2 * unit,
                updates=checks,
            ),
        ),
        "incorrect probe summary",
    )
    a = _repeat(p1, c1, checks[0], probe=True)
    b = _repeat(p2, c2, checks[1], probe=True)
    replay = proof["trace_replay"]
    t = _repeat(trace, c2, replay, probe=False)
    cost = proof["execution"]
    fields = dict(
        version=execution.VERSION,
        step=start + 2,
        width=width,
        batch=16,
        positions=unit,
        world=m.WORLD,
        instrumented_seconds=trace["seconds"],
        replay_seconds=c2["seconds"],
    )
    check(
        m.digest(cost) == replay["execution_canonical_sha256"]
        and set(cost) == set(fields) | {"operators", "phases", "total", "workers"}
        and m._same({k: cost[k] for k in fields}, fields),
        "wrong execution trace or timing",
    )
    _operators(cost)
    _workers(cost, width, 16)
    return dict(
        max_restart_sample=max(a, b),
        max_trace_sample=t,
        matrix_flops=cost["total"]["matrix_flops"],
        execution=m.digest(cost),
    )


def compare(plan, first, second, *, pins, audits, audit_pins, parent_meta):
    """Use the independent state_score parent metadata digest. Keep both full reports private."""
    try:
        check(
            pin(parent_meta)
            and len(audits) == len(audit_pins) == 2
            and tuple(map(m.digest, audits)) == tuple(audit_pins),
            "wrong controller witness",
        )
        value = m.compare(plan, first, second, pins=pins)
        detail = {
            record["mode"]: _audit(plan, record, proof, parent_meta)
            for record, proof in zip((first, second), audits, strict=True)
        }
        return dict(summary=value, controller=detail, approved=False)
    except (TypeError, KeyError, IndexError, AttributeError, OverflowError) as error:
        raise ValueError("malformed controller audit") from error
