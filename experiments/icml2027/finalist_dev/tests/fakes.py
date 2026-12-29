"""Fabricate operation summaries, clock events and serving cells without touching any model or data."""

from copy import deepcopy
import hashlib
from pathlib import Path

from data import PANEL, TOKENIZER, bundle_path, bundles
from evaluation import linked, serving
from evaluation.long_context import digest
from evaluation.tests.test_development import shard
from training.config import Recipe
from finalist_dev import bridge, clocks, development, profiler, reports


def releases(monkeypatch):
    files = {bundle_path(Path("."), i).name: digest(i) for i, *_ in bundles()}
    files["screen"] = reports.SCREEN_RELEASE
    monkeypatch.setattr(
        reports, "INVENTORY", hashlib.sha256("".join(files.values()).encode()).hexdigest()
    )
    return files


def receipts(key, step, files, *, teacher=False):
    family = "linear" if key == "ar" else None
    a = (
        dict(size="200m", decoder="ar", family=family)
        if family
        else dict(
            size="200m",
            decoder="diffusion",
            correction="surviving",
            rounds=2,
            refinement="diffusion" if teacher else "deterministic",
        )
    )
    recipe = Recipe(
        id=key,
        model="controls" if family else "research",
        architecture=a,
        pin_hours=[1.0],
        pin_steps=[128, 512],
        steps=step,
        teacher_sha256=digest("teacher") if teacher else None,
    ).fixed()
    replay = dict(
        step=2,
        execution_sha256=digest(key),
        checks=[dict(values=31, max_abs=0.0) for _ in range(8)],
    )
    data = {
        bundle_path(Path("."), i).name: files[bundle_path(Path("."), i).name]
        for i, *_ in bundles()
        if i <= step
    }
    return dict(
        recipe=recipe,
        sha256=digest([key, step]),
        source=digest([key, "source"]),
        world=8,
        seed=42,
        step=step,
        tokens=step * 524288,
        hours=step / 100,
        release_sha256=digest([key, "release"]),
        inventory=reports.INVENTORY,
        long_dev=reports.LONG_DEV,
        screen=reports.SCREEN_RELEASE,
        data=data,
        config={k: v for k, v in a.items() if k != "size"},
        replays={"0": replay},
    )


def worker_parts(sha, *, ar=False, shift=0.0):
    value = shard("ar" if ar else "diffusion", shift=shift)
    value["world"] = 8
    if ar:
        value.update(family="linear", region_metric="unavailable")
        for row in value["trials"]:
            row.update(dict.fromkeys(development.controls.ROUTE_FIELDS))
    return [
        dict(
            checkpoint=sha,
            observer=development.source_id(),
            part=dict(value, rank=r, rows=value["rows"][r::8], trials=value["trials"][r::8]),
        )
        for r in range(8)
    ]


def aggregate(meta):
    key = meta["recipe"]["id"]
    step = meta["step"]
    profile = dict(
        stage=0,
        width=16384,
        warmup=20,
        measured=100,
        first=21,
        last=120,
        training_throughput=50000.0,
        peak_board_fraction=0.8,
    )
    cost = dict(world=8, mass_audit=dict(coordinates=100, nonfinite=0, flagged=0))
    intervals = []
    for i in range(128, step + 1, 128):
        val = dict(first=i - 127, last=i, positions=i * 524288, train_seconds=100.0)
        if i in (512, 2048):
            sha = digest([key, i])
            d = development.aggregate(worker_parts(sha, ar=key == "ar"), checkpoint=sha)[
                "development"
            ]
            d["linked"] = dict(
                oracle=False,
                protocol=linked.VERSION,
                bindings=linked.BINDINGS,
                split="development",
                panel=PANEL,
                tokenizer=TOKENIZER,
                world=8,
                decoder=d["decoder"],
                overall=dict(queries=512, tokens=1999, learned=dict(causal_nll=2.08)),
            )
            val["development"] = d
        intervals.append(val)
    return dict(
        status="complete",
        step=step,
        world=8,
        seed=42,
        split="development",
        recipe=meta["recipe"],
        source=meta["source"],
        checkpoint=meta["sha256"],
        positions=meta["tokens"],
        profiles=[dict(profile=profile, cost=cost, replay=meta["replays"]["0"])],
        intervals=intervals,
        trainer_gpu_hours=meta["hours"] + 0.003,
        params=200000000,
        trainable=200000000,
        teacher_params=199635840 if meta["recipe"]["teacher_sha256"] else 0,
        receipt=dict(
            id=key,
            release=meta["release_sha256"],
            commit=digest("commit"),
            attempts=1 if step == 512 else 3,
            spec=digest([key, step, "spec"]),
            scheduler_gpu_hours=meta["hours"] + 0.1,
        ),
    )


def logs(stop=2048, pauses=(1001,)):
    rows = []
    events = []
    attempt = 1
    for step in range(1, stop + 1):
        h = step / 100
        rows.append(dict(step=step, width=16384, tokens=step * 524288, hours=h, batch=32, stage=0))

        def event(kind, delta):
            events.append(dict(event=kind, step=step, hours=h + delta, attempt=str(attempt)))

        if step == 2:
            event("replayed", -0.0001)
        event("update", 0.0001)
        if step < 3 or step in pauses or step % 128 == 0 or step == 100:
            event("checkpoint", 0.001)
        if step < 3:
            event("restored", 0.002)
        if step in pauses or step in (512, 2048):
            event("exit", 0.003)
            attempt += 1
    return rows, events


def manifest():
    return dict(
        policy=digest(profiler.policy()),
        source=profiler.source_id(),
        cells=[digest(["cell", i]) for i in range(5)],
    )


def serving_record(sha, m, scale=1.0):
    cells = []
    for i, workload in enumerate(m["cells"]):
        b = 8 if i == 4 else 1
        duration = (3 if b == 8 else 1) * scale
        samples = [
            dict(
                full_prefill_seconds=duration,
                request_seconds=2 * duration,
                ttft=1.1 * duration,
                prompt_seconds=duration,
                generation_seconds=duration,
                board_joules=None,
                board_watts=None,
            )
            for _ in range(5)
        ]
        cells.append(
            dict(
                version=serving.VERSION,
                checkpoint=sha,
                workload=workload,
                hardware=dict(
                    device="H100 synthetic", gpus=1, precision="bf16", torch="mock", cuda="mock"
                ),
                batch=b,
                span=16384,
                request_tokens=16128,
                output_tokens=256,
                warmups=1,
                repeats=5,
                output_sha256=digest(["text", i]),
                samples=samples,
                summary=serving.summary(samples, b, 256, None, True),
            )
        )
    return dict(split="development", checkpoint=sha, workload=digest(m), cells=cells)


def fixture(monkeypatch, *, target=10.0, pauses=(1001,)):
    files = releases(monkeypatch)
    m = manifest()
    screens = {}
    entries = {}
    for k in ("loop", "ar"):

        def make(step):
            meta = receipts(k, step, files)
            doc = aggregate(meta)
            return reports.snapshot(doc, meta, files, expected_report=digest(doc))

        screen = screens[k] = make(512)
        end = make(2048)
        clock = clocks.compact(*logs(pauses=pauses))
        pick = clocks.choose(clock, target=target, tolerance=0.02)["published"]
        meta = receipts(k, pick["step"], files)
        sha = meta["sha256"]
        entry = entries[k] = dict(
            status="complete",
            endpoint=end,
            clock=clock,
            matched=meta,
            serving=dict(positions=serving_record(end["checkpoint"], m)),
        )
        if pick["step"] < 2048:
            entry["serving"]["gpu_hours"] = serving_record(sha, m)
            entry["rescore"] = development.aggregate(
                worker_parts(sha, ar=k == "ar", shift=0.1), checkpoint=sha
            )
    lock = bridge.shortlist(screens, list(screens), m, target_hours=target)
    return lock, entries, files


def review(lock, entries, files):
    pin = digest(lock)
    return bridge.review(
        lock, entries, files, expected=pin, expected_evidence=bridge.evidence_id(pin, entries)
    )
