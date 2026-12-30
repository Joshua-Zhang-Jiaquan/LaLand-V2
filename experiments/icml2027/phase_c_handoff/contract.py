"""Bind a development plan to a fully replayed and independently pinned training cohort."""

from pathlib import Path
import re

from data import check
from evaluation.long_context import digest, is_hash
from finalist_dev import bridge, clocks, records, reports
from finalist_worker import contract as worker
from nomination import linear
from ops import controller as ops, report
from phase_c_intake import evidence as intake, review as r
from training import audit, config

VERSION = "phase-c-finalist-handoff-v1"
END = clocks.END
ROOT = Path(__file__).resolve().parent
SCORE = "score-finalists"
TOL = 1e-6


def implementation():
    # The approved worker can be staged separately from this read-only controller.
    dep = {}
    for package in ("phase_c_handoff", "analysis_dev", "campaign", "nomination", "phase_d_parent"):
        for path in (ROOT.parent / package).glob("*.py"):
            dep[str(path.relative_to(ROOT.parent))] = ops.digest(path)
    for mod in ("long_context", "decision"):
        dep[mod] = ops.digest(ROOT.parent / "evaluation" / (mod + ".py"))
    return digest(
        dict(local=dep, intake=r.source(), review=bridge.analysis_id(), worker=worker.fixed())
    )


def score_release(private, ticket):
    """No checkout or network. The executable dependencies must match this reader."""
    tree = intake.release(private, ticket)
    repo = ROOT.parents[2]
    files = []
    for name in (
        "architecture",
        "controls",
        "training",
        "evaluation",
        "finalist_dev",
        "finalist_worker",
    ):
        folder = ROOT.parent / name
        expected = {
            p.relative_to(folder)
            for p in folder.rglob("*.py")
            if "tests" not in p.relative_to(folder).parts
        }
        staged = tree / folder.relative_to(repo)
        check(
            expected and {p.relative_to(staged) for p in staged.rglob("*.py")} == expected,
            "wrong worker source inventory",
        )
        files.extend(folder / p for p in expected)
    files.extend(
        ROOT.parent / "ops" / p for p in ("__init__.py", "controller.py", "worker.py", "worker.sh")
    )
    files.extend(
        repo / "experiments/hl-block200" / p
        for p in ("data.py", "evaluate.py", "links.py", "model.py")
    )
    for p in files:
        check(
            ops.digest(r.file(tree / p.relative_to(repo))) == ops.digest(r.file(p)),
            "scoring release differs from the reviewed implementation",
        )
    return tree


def roster(ticket, lock):
    check(
        set(ticket)
        == {
            "version",
            "approval",
            "shortlist",
            "id",
            "minutes",
            "commit",
            "release",
            "plan",
            "terminals",
            "exceptions",
        }
        and ticket["version"] == VERSION
        and all(is_hash(ticket[k]) for k in ("approval", "shortlist", "plan", "commit", "release"))
        and type(ticket["minutes"]) is int
        and 15 <= ticket["minutes"] <= 2880
        and type(ticket["id"]) is str
        and re.fullmatch(r"score-finalists(?:-[a-z0-9-]+)?", ticket["id"])
        and len(ticket["id"]) <= 37,
        "invalid score review",
    )
    bridge._lock(lock, ticket["shortlist"])
    done, omitted = ticket["terminals"], ticket["exceptions"]
    check(
        type(done) is dict
        and type(omitted) is dict
        and 1 <= len(done) <= len(lock["finalists"]) <= 4
        and len(lock["finalists"]) == len(set(lock["finalists"]))
        and not done.keys() & omitted.keys()
        and done.keys() | omitted.keys() == set(lock["finalists"])
        and all(
            set(v) == {"evidence", "report"} and all(map(is_hash, v.values()))
            for v in done.values()
        )
        and len({p["evidence"] for p in done.values()}) == len(done),
        "missing, repeated or foreign terminal",
    )
    for name, row in omitted.items():
        check(
            set(row) == {"id", "status", "audit", "from_checkpoint"}
            and row["id"] == name
            and row["status"] in ("held", "failed")
            and is_hash(row["audit"])
            and row["from_checkpoint"] == lock["screens"][name]["checkpoint"],
            "unreviewed omission",
        )
    return sorted(done)


def cases(raw):
    """Same sorted commitment as finalist_worker.evidence._distribution. Return no case IDs."""
    check(
        len(raw["rows"]) == 256 and len(raw["trials"]) == 40 and not raw["constructed"],
        "wrong terminal development panel",
    )
    events = [
        ["suffix", x["domain"], x["id"], x["source"], x["suffix"], x["bytes"]] for x in raw["rows"]
    ]
    events.extend(["binding", x["domain"], x["id"], x["source"], x["gap"]] for x in raw["trials"])
    check(
        len({tuple(v[:3]) for v in events}) == 296
        and all(is_hash(x[3]) and (x[0] != "suffix" or is_hash(x[4])) for x in events),
        "missing case commitments",
    )
    return digest(sorted(events))


def terminal(private, pilot, template, ticket, lock, name, releases):
    """Run the intake's terminal-only branch under the caller's shared dispatch lease."""
    item = ticket["terminals"][name]
    closed = intake.build(
        private, pilot, template, ticket["approval"], ticket["shortlist"], name, terminal=True
    )
    receipt = closed["evidence"]
    check(
        closed["dispatched"] is False
        and closed["evidence_sha256"] == digest(receipt) == item["evidence"]
        and receipt["name"] == name
        and receipt["approval"] == ticket["approval"]
        and receipt["shortlist"] == ticket["shortlist"]
        and receipt["version"] == intake.VERSION
        and receipt["implementation"] == r.source(),
        "different terminal evidence",
    )
    folder = private / "results" / name
    trace = records.timeline(
        r.file(folder / "training.jsonl").read_bytes(),
        r.file(folder / "cost.jsonl").read_bytes(),
        expected_training=receipt["training_sha256"],
        expected_costs=receipt["costs_sha256"],
    )
    screen = lock["screens"][name]
    match = bridge.schedule(lock, expected=ticket["shortlist"], name=name, clock=trace)
    check(match["eligible"] and digest(match) == digest(receipt["match"]), "clock crossing changed")
    point = match["published"]["step"]
    steps = sorted({point, END})
    refs = [f"results/{name}/step-{i:06d}.pt" for i in steps]
    meta = [r.load((private / path).with_suffix(".json")) for path in refs]
    check(
        receipt["checkpoints"] == refs
        and receipt["pins"] == [m["sha256"] for m in meta]
        and type(receipt.get("retained")) is dict
        and receipt["retained"]
        == {
            str(k): digest(r.load(folder / f"step-{k:06d}.json"))
            for k in trace["published"]
            if k >= clocks.SCREEN
        }
        and all(
            m["step"] == i
            and receipt["retained"][str(i)] == digest(m)
            and m["hours"] == trace["hours"][i - 1]
            and all(v == screen[k] for k, v in reports.cursor(m, releases).items())
            for m, i in zip(meta, steps, strict=True)
        ),
        "wrong payload or terminal retention",
    )
    # Recompute the aggregate from its original development records. Keep raw rows private.
    aggregate = linear.research(private, name)
    teacher = audit.receipt(private / "results/obj-a1r1-s42", 128) if screen["teacher"] else None
    endpoint = linear.snapshot(
        aggregate, meta[-1], releases, expected_report=item["report"], teacher=teacher
    )
    bridge._continuation(screen, endpoint, trace)
    automatic = aggregate["intervals"][-1]["development"]
    raw = r.load(folder / f"dev-{END}.json")
    check(
        report.causal_development(raw, meta[-1]["recipe"]["model"]) == automatic
        and raw["hours"] == endpoint["hours"],
        "changed terminal measurements",
    )
    entry = dict(status="complete", endpoint=endpoint, clock=trace, matched=meta[0])
    return dict(entry=entry, auto=automatic, cases=cases(raw), paths=refs, pins=receipt["pins"])


def bind_plan(private, pilot, lock, ticket, members):
    ordered = sorted(ticket["terminals"])
    check(
        set(members) == set(ordered) and len({x["cases"] for x in members.values()}) == 1,
        "missing arm or nonpaired training cases",
    )
    names = [p for k in ordered for p in members[k]["paths"]]
    pins = [h for k in ordered for h in members[k]["pins"]]
    spec = dict(
        kind="score",
        phase="evaluate",
        id=ticket["id"],
        minutes=ticket["minutes"],
        checkpoints=names,
        finalist_plan=ticket["plan"],
        oracle=False,
        language=False,
    )
    ops.validate_spec(spec)
    path = r.file(ops.finalist_plan(private, spec))
    plan = worker.load_plan(path, ticket["plan"])
    check(
        plan["manifest"] == lock["manifest"]
        and plan["workload"] == lock["serving_workload"]
        and plan["code"]["observer"] == lock["observer"]
        and sorted(plan["arms"]) == ordered
        and len(plan["items"]) == len(names)
        and [it["sha256"] for it in plan["items"]] == pins,
        "different cost or terminal checkpoint, workload or observer",
    )
    # Same enrollment path as the frozen CPU plan builder. The intake has already hashed
    # every retained payload. Check the actual panel, tokenizer and ordered sidecars.
    actual, _ = worker.inspect(
        [private / path for path in names], pins, pilot, lock["serving_workload"], prepare=False
    )
    check(digest(actual) == digest(plan), "plan order or checkpoint metadata changed")
    inputs = dict(zip(names, pins, strict=True))
    check(ops.check_inputs(private, pilot, spec) == inputs, "ledger or score inputs changed")
    return spec, inputs


def assemble(private, pilot, review):
    root = private / "locks/phase-c"
    ticket = r.pinned(root, review)
    proposal = r.pinned(root, ticket["approval"])
    lock = proposal["shortlist"]
    ordered = roster(ticket, lock)
    template = r.load(pilot / "request-003.json")
    releases = config.releases(pilot)
    members = {
        name: terminal(private, pilot, template, ticket, lock, name, releases) for name in ordered
    }
    spec, inputs = bind_plan(private, pilot, lock, ticket, members)
    score_release(private, ticket)
    op = dict(
        version=VERSION,
        review=review,
        shortlist=ticket["shortlist"],
        approval=ticket["approval"],
        implementation=implementation(),
        template=digest(template),
        commit=ticket["commit"],
        release=ticket["release"],
        attempt="001",
        spec=spec,
        inputs=inputs,
        cases=members[ordered[0]]["cases"],
        workload=lock["serving_workload"],
        terminals=ticket["terminals"],
        exceptions=ticket["exceptions"],
        reserve_gpu_hours=ticket["minutes"] * 8 / 60,
    )
    return op, template, lock, members, releases
