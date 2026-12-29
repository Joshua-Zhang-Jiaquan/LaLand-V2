"""Reconcile screen, continuation, matched-clock, and serving evidence for selection."""

import hashlib
from pathlib import Path

from data import PANEL, check
from evaluation.long_context import digest, is_hash
from confirmation import selection
from . import clocks, development, profiler, reports

VERSION = "finalist-development-v1"


def analysis_id():
    files = {path.name: path for path in Path(__file__).parent.glob("*.py")}
    files["confirmation.selection"] = Path(selection.__file__)
    return digest(
        {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in files.items()}
    )


def contrasts(ranking, results):
    """All observed iterative versus single-pass pairs on both predeclared budgets."""
    scores = ranking["finalists"]
    comparisons = []
    for a in sorted(k for k, r in scores.items() if r["iterative"]):
        for b in sorted(k for k, r in scores.items() if not r["iterative"]):
            chosen = ranking["selected"] == dict(
                candidate=scores[a]["variant"], control=scores[b]["variant"]
            )
            pair = dict(candidate=a, control=b, selected=chosen)
            for basis in ("positions", "gpu_hours"):
                left, right = scores[a][basis], scores[b][basis]
                x, y = results[a][basis], results[b][basis]
                pair[basis] = dict(
                    candidate_positions=x["positions"],
                    control_positions=y["positions"],
                    candidate_hours=left["hours"],
                    control_hours=right["hours"],
                    relative_hour_gap=max(left["hours"], right["hours"])
                    / min(left["hours"], right["hours"])
                    - 1,
                    causal_relative_gain=1 - left["causal"] / right["causal"],
                    domain_relative_gain={d: 1 - x["nll"][d] / y["nll"][d] for d in x["nll"]},
                    net_exact_gain=left["net_exact"] - right["net_exact"],
                    request_seconds_per_token_ratio=left["seconds_per_token"]
                    / right["seconds_per_token"],
                )
            comparisons.append(pair)
    return comparisons


def shortlist(screens, finalists, manifest, *, target_hours, tolerance=0.02, other=None):
    """Build and register this object before a continuation. Supply the complete campaign roster."""
    clocks.bounds(target_hours, tolerance)
    roster = dict(screens)
    for name, entry in (other or {}).items():
        check(
            name not in roster
            and entry["seed"] == 42
            and is_hash(entry["audit"])
            and is_hash(entry["release"])
            and is_hash(entry["variant"])
            and entry["status"] in ("failed", "held", "complete")
            and (
                entry["status"] != "complete"
                or (
                    entry["step"] == clocks.SCREEN
                    and entry["positions"] == clocks.SCREEN * clocks.PER_STEP
                    and is_hash(entry["checkpoint"])
                )
            ),
            "unverified non-finalist",
        )
        roster[name] = entry
    check(
        1 <= len(finalists) <= 4
        and len(set(finalists)) == len(finalists)
        and set(finalists) <= screens.keys()
        and len(roster) <= 38
        and len({r["variant"] for r in roster.values()}) == len(roster),
        "invalid finalist or screen count",
    )
    orders = set()
    for name, r in screens.items():
        check(
            r["step"] == clocks.SCREEN
            and r["id"] == name
            and r["seed"] == 42
            and r["inventory"] == reports.INVENTORY
            and is_hash(r["order"])
            and r["status"] == "complete"
            and is_hash(r["aggregate"])
            and is_hash(r["receipt"]),
            "invalid screen",
        )
        orders.add(r["order"])
        if name in finalists:
            check(
                r["qualified"] is True and r["exit_hours"] + r["teacher_hours"] < target_hours,
                "unqualified or pre-screen clock",
            )
    check(len(orders) == 1, "unmatched training orders")
    return dict(
        protocol=selection.VERSION,
        extension=VERSION,
        analysis=analysis_id(),
        seed=42,
        screens=roster,
        finalists=sorted(finalists),
        tolerance=tolerance,
        target_hours=target_hours,
        order=orders.pop(),
        inventory=reports.INVENTORY,
        panel=PANEL,
        serving_workload=profiler.validate(manifest),
        manifest=manifest,
        clock=clocks.VERSION,
        observer=development.source_id(),
    )


def _lock(lock, expected):
    check(
        digest(lock) == expected
        and lock["extension"] == VERSION
        and lock["analysis"] == analysis_id()
        and lock["protocol"] == selection.VERSION
        and lock["observer"] == development.source_id()
        and lock["clock"] == clocks.VERSION
        and lock["panel"] == PANEL
        and lock["inventory"] == reports.INVENTORY
        and profiler.validate(lock["manifest"]) == lock["serving_workload"],
        "changed finalist registration",
    )


def _continuation(screen, endpoint, clock):
    check(
        endpoint["step"] == clocks.END
        and endpoint["status"] == "complete"
        and endpoint["qualified"] is True
        and endpoint["checkpoint"] != screen["checkpoint"]
        and endpoint["attempts"] > screen["attempts"]
        and endpoint["scheduler_hours"] >= screen["scheduler_hours"]
        and all(
            screen[k] == endpoint[k]
            for k in (
                "id",
                "seed",
                "source",
                "release",
                "variant",
                "architecture",
                "recipe",
                "family",
                "decoder",
                "rounds",
                "teacher",
                "teacher_hours",
                "inventory",
                "order",
                "params",
                "trainable",
                "commit",
                "profile",
            )
        ),
        "unverified continuation lineage",
    )
    check(
        all(endpoint["intervals"].get(k) == v for k, v in screen["intervals"].items()),
        "changed screen intervals",
    )
    clocks.check_clock(clock, screen, endpoint)


def schedule(lock, *, expected, name, clock):
    """Determine which checkpoint to preserve and evaluate. No score is consulted."""
    _lock(lock, expected)
    check(name in lock["finalists"], "not a finalist")
    s = lock["screens"][name]
    check(
        clock["protocol"] == clocks.VERSION
        and clock["hours"][clocks.SCREEN - 1] == s["hours"]
        and clock["exits"][str(clocks.SCREEN)] == s["exit_hours"],
        "unrelated screen clock",
    )
    return clocks.choose(
        clock,
        target=lock["target_hours"],
        tolerance=lock["tolerance"],
        teacher_hours=s["teacher_hours"],
    )


def _point(lock, *, screen, cursor, score, receipt):
    checks = profiler.score(receipt, checkpoint=cursor["sha256"], manifest=lock["manifest"])
    row = dict(
        split="development",
        oracle=False,
        panel=PANEL,
        checkpoint=cursor["sha256"],
        serving_workload=lock["serving_workload"],
        step=cursor["step"],
        positions=cursor["tokens"],
        hours=cursor["hours"],
        teacher_hours=screen["teacher_hours"],
        seconds_per_token=checks["seconds_per_token"],
        nll=score["nll"],
        net=score["net"],
    )
    return row, checks


def evidence_id(expected, records):
    return digest(dict(shortlist=expected, records=records))


def review(lock, records, releases, *, expected, expected_evidence):
    """Require a complete, independently witnessed measurement packet. Never schedule work."""
    _lock(lock, expected)
    check(
        set(records) == set(lock["finalists"])
        and reports.order_id(releases) == lock["order"]
        and evidence_id(expected, records) == expected_evidence,
        "changed or incomplete evidence",
    )
    result = {}
    prices = {}
    timelines = {}
    hardware = None
    for name in lock["finalists"]:
        entry = records[name]
        s = lock["screens"][name]
        base = {k: s[k] for k in ("seed", "release", "variant", "order", "inventory")}
        base.update(from_checkpoint=s["checkpoint"], status=entry["status"])
        if entry["status"] in ("held", "failed"):
            check(
                is_hash(entry["audit"])
                and entry["id"] == name
                and entry["from_checkpoint"] == s["checkpoint"],
                "missing failure audit",
            )
            result[name] = dict(base, audit=entry["audit"])
            continue
        check(entry["status"] == "complete", "unknown finalist outcome")
        e = entry["endpoint"]
        clock = entry["clock"]
        _continuation(s, e, clock)
        match = timelines[name] = schedule(lock, expected=expected, name=name, clock=clock)
        check(match["eligible"], "no eligible published checkpoint at registered cost")
        chosen = match["published"]
        meta = entry["matched"]
        lineage = reports.cursor(meta, releases)
        check(
            all(v == s[k] for k, v in lineage.items())
            and meta["step"] == chosen["step"]
            and meta["hours"] == chosen["trainer_hours"]
            and meta["sha256"] != s["checkpoint"],
            "wrong matched checkpoint",
        )
        end_cursor = dict(
            sha256=e["checkpoint"], step=e["step"], tokens=e["positions"], hours=e["hours"]
        )
        final, perf = _point(
            lock,
            screen=s,
            cursor=end_cursor,
            score=e["score"],
            receipt=entry["serving"]["positions"],
        )
        if meta["step"] == clocks.END:
            check(
                digest(meta) == e["receipt"]
                and entry.get("rescore") is None
                and set(entry["serving"]) == {"positions"},
                "endpoint must share measurement",
            )
            timed, perf_time = final, perf
        else:
            check(
                meta["sha256"] != e["checkpoint"]
                and set(entry["serving"]) == {"positions", "gpu_hours"},
                "missing distinct cost measurement",
            )
            fresh = entry["rescore"]
            check(
                fresh["checkpoint"] == meta["sha256"] and fresh["observer"] == lock["observer"],
                "independent development rescore required",
            )
            values = development.scores(
                fresh["development"], family=s["family"], decoder=s["decoder"]
            )
            timed, perf_time = _point(
                lock, screen=s, cursor=meta, score=values, receipt=entry["serving"]["gpu_hours"]
            )
        if hardware is None:
            hardware = perf["hardware"]
        check(perf["hardware"] == perf_time["hardware"] == hardware, "unmatched serving hardware")
        prices[name] = dict(positions=perf, gpu_hours=perf_time)
        result[name] = dict(
            base,
            positions=final,
            gpu_hours=timed,
            endpoint=e["aggregate"],
            clock=digest(clock),
            evidence=digest(entry),
        )
    packet = dict(shortlist=lock, results=result)
    ranking = selection.score(packet, expected_sha256=expected)
    return dict(
        protocol=VERSION,
        split="development",
        evidence=expected_evidence,
        packet=packet,
        selection=ranking,
        selection_sha256=digest(ranking),
        comparisons=contrasts(ranking, result),
        timelines=timelines,
        serving=prices,
        review_required=True,
    )
