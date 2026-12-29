"""Artificial model receipts, clock crossings and sequential synthetic rank packets."""

from types import SimpleNamespace
import math

from evaluation import development as dev
from evaluation.long_context import digest
from finalist_dev import development
from finalist_dev.tests import fakes as protocol
from finalist_worker import contract as worker, evidence
from finalist_worker.tests.fakes import parts
from phase_c_intake import evidence as intake, operator as train
from phase_c_intake.tests import fakes as source
from ops import controller as ops
from phase_c_handoff import contract as c


def publish(z, obj):
    pin = digest(obj)
    source.save(z.locks / (pin + ".json"), obj)
    return pin


def continue_to_end(z, name):
    cutoff = math.ceil(z.proposal["clock"]["target_hours"] * 100)
    for pauses in ((cutoff,), (cutoff, 2048)):
        note = train.execute(**z.kw, name=name)
        approval = publish(z, note["operation"])
        out = train.execute(**z.kw, operation=approval, dispatch=True)
        work = z.private / "ledger" / name / out["operation"]["attempt"]
        source.close(work, out["receipt"]["job"])
        meta, *_ = source.history(z, z.specs[name], pauses)
    raw = dev.aggregate([parts(name, rank) for rank in range(8)])
    report = protocol.aggregate(meta)
    report["receipt"].update(commit=source.screens.ORIGIN, scheduler_gpu_hours=18.0)
    auto = report["intervals"][-1]["development"]
    auto.update({k: v for k, v in raw.items() if k not in ("rows", "trials", "constructed")})
    raw.update(hours=meta["hours"], linked=auto["linked"])
    source.save(z.private / "results" / name / "dev-2048.json", raw)
    z.reports[name] = report
    result = train.execute(**z.kw, name=name, terminal=True)
    return result["evidence"]


def setup(tmp_path, mp):
    z = source.setup(tmp_path, mp)
    z.reports = {}
    z.names = z.proposal["shortlist"]["finalists"]
    z.terminal = {k: continue_to_end(z, k) for k in z.names}
    mp.setattr(c.report, "research", lambda root, name: z.reports[name])
    mp.setattr(
        c.report,
        "causal_development",
        lambda raw, family: {
            k: v for k, v in raw.items() if k not in ("rows", "trials", "constructed", "hours")
        },
    )
    score_commit = digest("inert-score")
    score = z.private / "release" / score_commit
    mp.setattr(c, "score_release", intake.release)
    manifest = []
    for name in (
        "experiments/icml2027/finalist_worker/__main__.py",
        "experiments/icml2027/ops/worker.sh",
    ):
        path = score / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# inert")
        manifest.append(f"{ops.digest(path)}  {name}\n")
    (score / "files.sha256").write_text("".join(manifest))
    mp.setattr(worker.evaluate, "panel", lambda root: "fake")
    mp.setattr(worker.profiler, "workload", lambda data: protocol.manifest())
    mp.setattr(
        worker.frozen, "_validate_research", lambda meta, root: SimpleNamespace(**meta["recipe"])
    )
    original_sha = worker.sha
    mp.setattr(
        worker, "sha", lambda p: worker.TOKENIZER if p.name == "tokenizer.json" else original_sha(p)
    )
    z.id = c.SCORE
    z.plan = z.private / "locks" / z.id / "plan.json"
    paths = [z.private / p for value in z.terminal.values() for p in value["checkpoints"]]
    pins = [pin for value in z.terminal.values() for pin in value["pins"]]
    plan = worker.prepare(
        paths, pins, z.pilot, z.proposal["shortlist"]["serving_workload"], z.plan.parent
    )
    z.ticket = dict(
        version=c.VERSION,
        id=z.id,
        minutes=90,
        approval=z.kw["approval"],
        shortlist=z.kw["shortlist"],
        commit=score_commit,
        release=ops.digest(score / "files.sha256"),
        plan=plan,
        terminals={
            k: dict(evidence=digest(v), report=digest(z.reports[k])) for k, v in z.terminal.items()
        },
        exceptions={},
    )
    z.arguments = dict(private=z.private, pilot=z.pilot, review=publish(z, z.ticket))
    z.calls.clear()
    return z


def measure(z, *, shift=False):
    """Exercise the actual frozen receipt writer and verifier without starting any threads."""
    out = z.private / "results" / z.id
    worker.private_dir(out)
    plan = worker.load_plan(z.plan, z.ticket["plan"])
    stored = {}
    for i in worker.indices(plan):
        item = plan["items"][i]
        h = item["sha256"]
        ident = {
            k: item[k]
            for k in ("arm", "model", "positions", "step", "seed", "copy_dim", "source", "sha256")
        }
        ident.update(evaluator=plan["code"]["loader"], parameters=200000000)
        serving = protocol.serving_record(h, plan["manifest"], scale=0.005)
        for cell in serving["cells"]:
            cell.update(
                peak_allocated_bytes=100,
                peak_reserved_bytes=150,
                process_peak_rss_bytes=500,
                meter=None,
            )
        hw = serving["cells"][0]["hardware"]
        workers = []
        for rank in range(8):
            part = parts(item["arm"], rank)
            if shift and i == 1 and rank == 0:
                part["rows"][0]["long"]["nll"] += 0.5
            shard = dict(checkpoint=h, observer=plan["code"]["observer"], part=part)
            workers.append(dict(rank=rank, hardware=hw, identity=ident, shard=shard, seconds=1.0))
        rescore = development.aggregate([w["shard"] for w in workers], checkpoint=h)
        row = dict(
            identity=ident,
            workers=workers,
            serving=serving,
            rescore=rescore,
            profile_seconds=2.0,
            seconds=4.0,
        )
        stored[i] = evidence.store(out, plan, i, row)
    return evidence.finish(out, plan, z.ticket["plan"], stored, 20.0)
