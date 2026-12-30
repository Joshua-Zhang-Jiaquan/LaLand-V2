"""Synthetic 512-step worker histories and a memory-only scheduler."""

import json
from types import SimpleNamespace

from analysis_dev import screens
from campaign import matrix
from evaluation.long_context import digest
from finalist_dev import records, reports
from finalist_dev.tests import fakes
from nomination import clock, register
from ops import controller as ops
from phase_c_intake import evidence, operator, review
from training import config

SINGLE = "s17-lexical-s42"
LOOP = "s21-local-s42"


def save(path, item):
    path.parent.mkdir(parents=True, exist_ok=True)
    ops.save(path, item)


def pack(lines):
    return b"".join((json.dumps(row) + "\n").encode() for row in lines)


def metadata(arm, z, step):
    key = arm["id"]
    meta = fakes.receipts(key, step, z.files)
    cfg = config.Recipe(**arm["config"]).fixed()
    meta.update(
        source=screens.TRAINERS["research"],
        release_sha256=screens.LATENT_RELEASE if arm.get("teacher") else z.release,
        annotations=None,
        recipe=cfg,
        config={k: v for k, v in cfg["architecture"].items() if k != "size"},
    )
    return meta


def history(z, arm, pauses=(), scale=1):
    step = pauses[-1] if pauses else 512
    folder = z.private / "results" / arm["id"]
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "execution-16384.json").write_text(json.dumps(arm["id"]))
    rows, events = fakes.logs(stop=step, pauses=z.screen_pauses + pauses)
    for row in rows:
        row.update(seconds=2.0)
        if row["step"] > 512:
            row["hours"] = 5.12 + (row["hours"] - 5.12) * scale
    for e in events:
        if e["step"] > 512:
            e["hours"] = 5.12 + (e["hours"] - 5.12) * scale
    train, cost = pack(rows), pack(events)
    (folder / "training.jsonl").write_bytes(train)
    (folder / "cost.jsonl").write_bytes(cost)
    (folder / "status").write_text(
        "paused at checkpoint" if pauses and step != 2048 else "complete"
    )
    for i in sorted(set(range(512, step + 1, 128)) | set(pauses)):
        pt = folder / f"step-{i:06d}.pt"
        pt.write_bytes(str((arm["id"], i)).encode())
        m = metadata(arm, z, i)
        m.update(sha256=ops.digest(pt), hours=rows[i - 1]["hours"])
        save(pt.with_suffix(".json"), m)
    save(folder / "latest.json", dict(step=step, file=pt.name, sha256=m["sha256"]))
    return m, rows, train, cost


def close(work, job, ms=2700000):
    save(work / "closed.json", dict(job_id=job, status="job_succeeded", running_time_ms=ms))
    (work / "exit").write_text("0 1555")


def fake_q(z, op, data):
    z.calls.append(op)
    if op == "ListJobs":
        assert "job_restarting" in data["status_list"]
        return dict(jobs=z.peers, total=len(z.peers))
    if op == "GetJob":
        return z.jobs[data["job_id"]]
    assert op == "CreateJob" and data.is_file()
    j = f"fake-{len(z.jobs)}"
    z.jobs[j] = dict(ops.read(data), job_id=j, status="job_queuing", gpu_count=8, priority_name="4")
    return dict(job_id=j)


def setup(p, mp, screen_pauses=(), *, latent=False, shell=None):
    z = SimpleNamespace(
        private=p / "private",
        pilot=p / "pilot",
        calls=[],
        jobs={},
        peers=[],
        files=fakes.releases(mp),
        verified=[],
    )
    z.screen_pauses = screen_pauses
    z.locks = z.private / "locks/phase-c"
    z.run = z.private / "results" / SINGLE
    z.ledger = z.private / "ledger" / SINGLE
    z.template = dict(
        workspace_id="synthetic",
        project_id=ops.PROJECT,
        logic_compute_group_id=ops.GROUP,
        task_priority=4,
        name="reference",
        command="true",
        framework="pytorch",
        max_running_time_ms="172800000",
        framework_config=[
            dict(
                instance_count=1, instance_spec_price_info=dict(gpu_info=dict(gpu_type="H100 fake"))
            )
        ],
    )
    save(z.pilot / "request-003.json", z.template)
    save(z.pilot / "receipt-003.json", dict(Result=dict(job_id="reference")))
    z.jobs["reference"] = dict(
        z.template,
        job_id="reference",
        status="job_succeeded",
        running_time_ms=1000,
        gpu_count=8,
        priority_name="4",
    )
    (p / "hl-next16").mkdir()
    (p / "hl-next16/hold").touch()
    wheel = p / "runtime/wheels" / ops.TOKENIZERS
    wheel.parent.mkdir(parents=True)
    wheel.write_bytes(b"fake")
    mp.setattr(ops, "TOKENIZER_WHEEL", ops.digest(wheel))
    mp.setattr(ops, "q", lambda op, d: fake_q(z, op, d))
    mp.setattr(register, "PUBLIC", p / "public")

    def synthetic_inputs(private, name, screen, step):
        path = private / "screen/reports" / (name + ".json")
        return {str(path.relative_to(private)): ops.digest(path)}

    mp.setattr(evidence, "preservation", synthetic_inputs)
    mp.setattr(config, "releases", lambda path: z.files)
    mp.setattr(config, "INVENTORY", reports.INVENTORY)

    def fake_verified(folder, recipe, i):
        from training import audit

        audit.receipt(folder, i)
        z.verified.append((recipe.id, i))

    mp.setattr(evidence, "verify_optimizer", fake_verified)
    z.source = z.private / "release" / screens.ORIGIN
    lines = []
    for name in ["experiments/icml2027/training/train.py", "experiments/icml2027/ops/worker.sh"]:
        f = z.source / name
        f.parent.mkdir(parents=True)
        f.write_bytes(shell if shell and f.name == "worker.sh" else b"# synthetic, never executed")
        lines.append(f"{ops.digest(f)}  {name}\n")
    (z.source / "files.sha256").write_text("".join(lines))
    z.release = ops.digest(z.source / "files.sha256")
    mp.setattr(screens, "RELEASE", z.release)
    (z.private / "dispatch.lock").touch()
    catalog = matrix.catalog(register.ANCHOR)
    legacy = {
        f"obj-{i}-s42": dict(
            seed=42,
            status="complete",
            step=512,
            positions=268435456,
            audit=digest(["aggregate", i]),
            release=digest("objective"),
            checkpoint=digest(["objective", i]),
            variant=digest(["legacy", i]),
        )
        for i in range(6)
    }
    mp.setattr(register, "register", lambda path: ({}, catalog))
    mp.setattr(register, "legacy", lambda path, decision: dict(legacy))
    eligible, specs, rates, summaries = {}, {}, {}, []
    if latent:
        origin = z.private / "release" / screens.LATENT_ORIGIN
        worker = origin / "experiments/icml2027/ops"
        worker.mkdir(parents=True)
        paths = [worker / "latent_train.py", worker / "worker.sh"]
        for path in paths:
            path.write_bytes(
                shell if shell and path.name == "worker.sh" else b"# synthetic latent worker"
            )
        manifest = origin / "files.sha256"
        manifest.write_text(
            "".join(f"{ops.digest(path)}  {path.relative_to(origin)}\n" for path in paths)
        )
        mp.setattr(screens, "LATENT_RELEASE", ops.digest(manifest))
        path = z.private / matrix.TEACHER
        path.parent.mkdir(parents=True)
        path.write_bytes(b"teacher bytes")
        mp.setattr(matrix, "TEACHER_DIGEST", ops.digest(path))
        teacher = dict(
            recipe=dict(id=path.parent.name),
            sha256=matrix.TEACHER_DIGEST,
            step=128,
            world=8,
            tokens=128 * 524288,
            inventory=reports.INVENTORY,
            long_dev=reports.LONG_DEV,
            hours=1.25,
        )
        save(path.with_suffix(".json"), teacher)
        key = path.parent.name
        work = z.private / "ledger" / key / "001"
        teacher_spec = dict(phase="screen", id=key, minutes=75)
        save(work / "spec.json", teacher_spec)
        source = dict(
            name=key + "/001",
            phase="screen",
            spec=ops.digest(work / "spec.json"),
            commit=screens.LATENT_ORIGIN,
        )
        save(work / "manifest.json", source)
        req = evidence.request(z.template, z.private, z.pilot, work, teacher_spec, source)
        save(work / "request.json", req)
        save(work / "receipt.json", dict(job_id="teacher"))
        close(work, "teacher", ms=562500)
    for label in ("17-lexical", "23-latent" if latent else "21-local"):
        commit, release = screens.screen_origin(label, catalog[label])
        arm = matrix.experiment(label, catalog[label], screens.SUBJECT)
        name = arm["id"]
        meta, rows, train, cost = history(z, arm)
        count = len(screen_pauses) + 1
        for j in range(count):
            suffix = f"{j+1:03d}"
            work = z.private / "ledger" / name / suffix
            save(work / "spec.json", arm)
            save(work / "config.json", arm["config"])
            payload = dict(
                name=name + "/" + suffix,
                spec=ops.digest(work / "spec.json"),
                release=release,
                commit=commit,
                phase="screen",
                inputs={matrix.TEACHER: matrix.TEACHER_DIGEST} if arm.get("teacher") else {},
            )
            save(work / "manifest.json", payload)
            save(
                work / "request.json",
                evidence.request(z.template, z.private, z.pilot, work, arm, payload),
            )
            save(work / "receipt.json", dict(job_id=name + suffix))
            close(work, name + suffix, ms=2700000 // count)
        record = fakes.aggregate(meta)
        record["receipt"].update(
            spec=payload["spec"], commit=payload["commit"], scheduler_gpu_hours=6.0, attempts=count
        )
        save(z.private / "screen/reports" / (name + ".json"), record)
        save(register.PUBLIC / "screens" / (name + ".json"), record)
        screen = reports.snapshot(
            record,
            meta,
            z.files,
            expected_report=digest(record),
            teacher=teacher if arm.get("teacher") else None,
        )
        summary = register.result(screen, record)
        timeline = records.timeline(
            train, cost, expected_training=review.sha(train), expected_costs=review.sha(cost)
        )
        rates[name] = clock.rate(screen, rows)
        summary.update(
            rate_estimates=rates[name],
            training_sha256=review.sha(train),
            costs_sha256=review.sha(cost),
            timeline_sha256=digest(timeline),
        )
        summaries.append(summary)
        specs[name] = arm
        eligible[name] = screen
    decision, _ = register.register(register.PUBLIC)
    other = register.legacy(register.PUBLIC, decision)
    for label in catalog:
        name = f"s{label}-s42"
        if name not in specs:
            other[name] = dict(
                seed=42,
                status="held",
                audit=digest(name),
                release=z.release,
                variant=digest([name]),
            )
    mp.setattr(register, "review", lambda p, e: ([], other, []))
    mp.setattr(register, "observe", lambda *a, **k: (eligible, specs, rates, summaries))
    mp.setattr(register, "panel", lambda p: None)
    mp.setattr(register.profiler, "workload", lambda unused: fakes.manifest())
    preview = register.proposal(z.private, z.pilot)["preview"]
    z.proposal = register.proposal(z.private, z.pilot, reviewed=digest(preview))
    z.arm = specs[SINGLE]
    z.specs = specs
    z.kw = dict(
        private=z.private,
        pilot=z.pilot,
        approval=digest(z.proposal),
        shortlist=z.proposal["commitment"],
    )
    save(z.locks / (z.kw["approval"] + ".json"), z.proposal)
    return z


def preview(z):
    out = operator.execute(**z.kw, name=SINGLE)
    key = out["operation_sha256"]
    save(z.locks / (key + ".json"), out["operation"])
    return key
