"""Invented records only. No model, source documents, serving requests or runtime access."""

from contextlib import contextmanager
import json

import torch
from confirmation import contract as co, selection
from confirmation.review import grid_id, evidence_id
from confirmation.tests.test_review import fixture
from evaluation import serving
from evaluation.long_context import digest
from claim_audit import protocol as p

HARDWARE = dict(
    device="H100 fixture", gpus=1, precision="bf16", torch="synthetic", cuda="synthetic"
)


def meter(total):
    return dict(
        committed_tokens=total,
        h2d_bytes=0,
        d2h_bytes=0,
        state_host_bytes=0,
        state_device_bytes=16384,
        kv_host_bytes=0,
        kv_device_bytes=1024,
        index_host_bytes=0,
        index_device_bytes=4096,
        index_capacity=1024,
        index_occupied=875,
        inserted_pages=total // 16,
        index_queries=total // 32,
        index_candidates=128,
        selected_pages=16,
        candidate_misses=2,
        cache_hits=24,
        cache_misses=0,
        staged_pages=0,
        archive_host_bytes=0,
        archive_device_bytes=2048,
    )


def cell(c, spec, role, power):
    b, n = c["batch"], c["span"]
    rows = [
        [1 + i, 50] + [0] * 254 if role == "candidate" and i < 4 else [0] * 256 for i in range(b)
    ]
    sample = c["samples"][0]
    if power:
        sample.update(board_joules=300 * sample["request_seconds"], board_watts=300.0)
    c.update(
        repeats=spec["repeats"],
        samples=[sample.copy() for _ in range(spec["repeats"])],
        workload=p.workload(spec),
        hardware=HARDWARE.copy(),
        meter=meter(b * n),
        peak_allocated_bytes=120000,
        peak_reserved_bytes=180000,
        process_peak_rss_bytes=320000,
        output_sha256=digest(rows),
    )
    c["summary"] = serving.summary(
        c["samples"], b, 256, min(4, b) if role == "candidate" else 0, True
    )
    return rows


def wire(args, sections):
    packet, blind, targets = (sections[k] for k in ("packet", "predictions", "targets"))
    intent, seal, receipt = (args[k] for k in ("intent", "seal", "receipt"))
    args["published"] = seal["published"] = digest(intent)
    seal["targets_sha256"] = digest(targets)
    args["sealed"] = receipt["sealed"] = digest(seal)
    receipt["outputs_sha256"] = digest(blind)
    receipt["evidence"] = evidence_id(
        args["expected"], packet["comparisons"], packet["histories"], packet["timings"]
    )
    args["audited"] = digest(receipt)


def build(stage="transfer", power=True):
    base = fixture(stage)
    lock = base["lock"]
    packet = {
        k: base[k]
        for k in ("comparisons", "histories", "timings", "inventory", "nominees", "previous")
    }
    targets = dict(serving={}, far={})
    blind = dict(serving={}, far={})
    sections = dict(packet=packet, predictions=blind, targets=targets)
    specs = {}
    for seed, grid in packet["timings"].items():
        specs[seed] = []
        for n, b in p.GRID:
            gold = [[1 + i, 50] for i in range(b)]
            spec = dict(
                span=n,
                batch=b,
                seed=42,
                width=2,
                warmups=1,
                repeats=5,
                full=digest(["simulated full", n, b]),
                target=serving._tensor_identity(torch.tensor(gold, device="cpu")),
            )
            specs[seed].append(spec)
            targets["serving"][p.workload(spec)] = gold
        for role in co.ROLES:
            cp = grid[role][0]["checkpoint"]
            blind["serving"][cp] = {}
            # Preserve the writer's ordering independently of the canonical design.
            for entry in grid[role]:
                i = p.GRID.index((entry["span"], entry["batch"]))
                output = cell(entry, specs[seed][i], role, power)
                blind["serving"][cp][entry["workload"]] = output
            lock["serving"]["grids"][seed] = grid_id(grid[role])
    registered = lock["intent"] = co.intent_id(lock)
    expected = digest(lock)
    for pairs in packet["comparisons"].values():
        for pair in pairs:
            for role in co.ROLES:
                arm = pair[role]
                arm["protocol"] = expected
                outputs = blind["far"][arm["checkpoint"]] = {}
                for i, r in enumerate(x for x in arm["memory"] if x["gap"] > 262144):
                    s = r["source"]
                    a, b, c = (list(range(32 + i * 13 + j, 36 + i * 13 + j)) for j in (0, 4, 8))
                    targets["far"][s] = dict(prompt=r["prompt"], answer=a, alternate=b, fixed=c)
                    candidate = role == "candidate"
                    r.update(
                        latest=int(candidate),
                        stale=int(not candidate),
                        unrelated_before=1,
                        unrelated=int(candidate),
                    )
                    outputs[s] = dict(
                        prompt=r["prompt"],
                        first=0,
                        generated=[
                            a[:] if candidate else [0] * 4,
                            [0] * 4,
                            b[:] if candidate else a[:],
                            c[:],
                            c[:] if candidate else [0] * 4,
                        ],
                    )
    handoff = (
        base["previous"]
        if stage == "transfer"
        else selection.score(base["nominees"], expected_sha256=lock["shortlist"])
    )
    intent = dict(
        version=p.VERSION,
        analysis=p.analysis_id(),
        registered=registered,
        declared_at="2026-01-02T00:00:00Z",
        fixture=True,
        hardware=digest(HARDWARE),
        efficient=lock["models"]["control"].copy(),
        operator=digest("operator"),
        workloads=specs,
    )
    seal = dict(lock=expected, sealed_at="2026-01-03T00:00:00Z", custodian=digest("custodian"))
    receipt = dict(
        started_at="2026-01-04T00:00:00Z",
        completed_at="2026-01-05T00:00:00Z",
        reviewed_at="2026-01-06T00:00:00Z",
        reviewer=digest("reviewer"),
    )
    args = dict(
        intent=intent,
        registered=registered,
        lock=lock,
        expected=expected,
        handoff=handoff,
        seal=seal,
        receipt=receipt,
    )
    wire(args, sections)
    return args, sections


def reader(sections, events):
    @contextmanager
    def open_part(name):
        events.append(name)
        yield json.dumps(sections[name], allow_nan=False, separators=(",", ":")).encode("utf8")

    return open_part
