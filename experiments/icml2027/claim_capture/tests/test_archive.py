"""End-to-end in-memory rehearsal with the existing fictitious audit packet."""

from copy import deepcopy
from functools import lru_cache

import pytest
import torch

from claim_audit import protocol, review
from claim_audit.tests import synthetic
from claim_capture import archive, distance, plan, serving
from evaluation import long_context as mem
from evaluation import serving as original
from evaluation.long_context import digest

START = "2026-01-04T00:00:00Z"
STOP = "2026-01-05T00:00:00Z"


@lru_cache(maxsize=1)
def inputs():
    args, sections = synthetic.build("transfer")
    packet = sections["packet"]
    roster = {"efficient": {}}
    for basis, pairs in packet["comparisons"].items():
        roster[basis] = {
            str(pair["seed"]): {role: pair[role]["checkpoint"] for role in ("candidate", "control")}
            for pair in pairs
        }
    prompts = {
        r["source"]: r["prompt"]
        for r in packet["comparisons"]["positions"][0]["candidate"]["memory"]
    }
    params = dict(
        roster=roster,
        inventory=packet["inventory"],
        prompt_digests=prompts,
        **{k: v for k, v in args.items() if k not in ("receipt", "audited")},
    )
    return params, args, sections


@pytest.fixture(scope="module")
def full():
    return plan.prepare(**inputs()[0])


def test_preflight(full):
    assert len(full["memory"]) == 2000 and len(full["far"]) == 200
    assert len(full["routes"]) == 2 and len(full["grids"]) == 2
    assert full["fixture"] is True and full["stage"] == "transfer"
    for s in full["far"]:
        assert full["memory"][s]["gap"] > 262144
    for row in full["memory"].values():
        assert (row["gap"] > 262144) == (row["span"] == 524288 and row["depth"] >= 5)
    assert plan.check_plan(full, digest(full)) == full


@pytest.mark.parametrize(
    "field", ["published", "registered", "expected", "sealed", "prompts", "role", "inventory"]
)
def test_corrupted_identity(field):
    params = deepcopy(inputs()[0])
    if field == "prompts":
        m = params["prompt_digests"]
        m[next(iter(m))] = digest("changed")
    elif field == "role":
        r = params["roster"]["positions"]["45"]
        r["candidate"] = r["control"]
    elif field == "inventory":
        params["inventory"].pop()
    else:
        params[field] = digest("different")
    with pytest.raises(ValueError):
        plan.prepare(**params)


def test_checkpoint_reuse_and_extra_control():
    roster, lock = map(deepcopy, (inputs()[0]["roster"], inputs()[0]["lock"]))
    lock["serving"]["efficient"] = digest("distinct")
    with pytest.raises(ValueError):
        plan.assignments(roster, [45], lock)
    roster["efficient"]["45"] = roster["positions"]["45"]["control"]
    with pytest.raises(ValueError):
        plan.assignments(roster, [45], lock)
    roster["efficient"]["45"] = digest("another checkpoint")
    roster["gpu_hours"]["45"]["candidate"] = digest("earlier point")
    roles, cells = plan.assignments(roster, [45], lock)
    assert len(roles) == 3 and len(cells) == 2
    assert set(cells) == {roster["positions"]["45"]["candidate"], digest("another checkpoint")}


def test_bad_pin_start_or_incomplete(full):
    pinned = digest(full)
    for bad, start in ((digest("mismatch"), START), (pinned, full["sealed_at"])):
        with pytest.raises(ValueError):
            archive.Collector(full, pinned=bad, started_at=start)
    collector = archive.Collector(full, pinned=pinned, started_at=START)
    with pytest.raises(ValueError):
        collector.close(completed_at=STOP)
    with pytest.raises(ValueError):
        collector.close(completed_at=START)


def material(full, kind, cp, key):
    """Build observations matching the fictitious packet. No real inputs or model."""
    private = inputs()[2]
    if kind == "serving":
        cell = next(
            c
            for rows in private["packet"]["timings"]["45"].values()
            for c in rows
            if c["workload"] == key and c["checkpoint"] == cp
        )
        spec = full["grids"][cp][key]
        raw = dict(
            cell,
            workload=serving._blind_workload(spec),
            summary=original.summary(cell["samples"], cell["batch"], 256, None, True),
        )
        return raw, private["predictions"]["serving"][cp][key]
    assert kind == "memory"
    row = full["memory"][key]
    region = full["routes"][cp]
    placeholder = None if region == "unavailable" else 0
    routing = dict(**row, region_metric=region, **dict.fromkeys(mem.ROUTING, placeholder))
    pred = private["predictions"]["far"][cp].get(
        key, dict(prompt=row["prompt"], first=0, generated=[[0] * 4 for _ in mem.CONDITIONS])
    )
    # All probabilities are generated, identical and normalized. Argmax ties go to ID 0.
    scores = torch.zeros(4096, dtype=torch.float32).log_softmax(-1)
    return routing, pred, scores


def test_full_freeze_and_independent_review(full, monkeypatch):
    # Keep all real schedule counts. Reduce only the fabricated vocabulary in this fixture.
    monkeypatch.setattr(distance, "TEXT_VOCAB", 4096)
    pinned = digest(full)
    collector = archive.Collector(full, pinned=pinned, started_at=START)
    for cp in full["routes"]:
        for source in full["memory"]:
            collector.add_memory(cp, source, *material(full, "memory", cp, source))
    for cp, grid in full["grids"].items():
        for key in grid:
            collector.add_serving(cp, key, *material(full, "serving", cp, key))
    with pytest.raises(ValueError):
        collector.add_memory(cp, source, *material(full, "memory", cp, source))
    with pytest.raises(ValueError):
        collector.add_serving(cp, key, *material(full, "serving", cp, key))
    record, witness = collector.close(completed_at=STOP)
    with pytest.raises(ValueError):
        collector.close(completed_at=STOP)
    args, sections = inputs()[1:]
    assert witness == sections["predictions"]
    frozen = digest(record)

    def reader(*keys):
        return material(full, *keys)

    def verify(fn, blob=record, blind=witness):
        return archive.verify_archive(full, blob, blind, pinned=pinned, frozen=frozen, reader=fn)

    assert verify(reader) == args["receipt"]["outputs_sha256"]
    # The current audit reader can consume these two witness maps exactly.
    events = []
    checked = review.review(
        **args, reader=synthetic.reader(dict(sections, predictions=witness), events)
    )
    assert checked["fixture"] is True and checked["review_required"] is True
    assert events == ["packet", "predictions", "targets"]

    def link(
        plan_input=full,
        item=record,
        pin=pinned,
        freeze=frozen,
        packet=sections["packet"],
        **changes,
    ):
        metadata = dict(args, **changes)
        intent = metadata.pop("intent")
        return archive.link_review(
            plan_input, item, pinned=pin, frozen=freeze, intent=intent, pins=metadata, packet=packet
        )

    assert link() == digest(dict(plan=pinned, archive=frozen, receipt=args["audited"]))
    with pytest.raises(ValueError, match="^capture and review do not match$"):
        link(freeze=digest("changed"))
    for k, v in (
        ("started_at", "2026-01-04T00:00:01Z"),
        ("completed_at", "2026-01-05T00:00:01Z"),
        ("outputs_sha256", digest("other")),
    ):
        alternate = dict(record, **{k: v})
        with pytest.raises(ValueError):
            link(item=alternate, freeze=digest(alternate))
    with pytest.raises(ValueError):
        link(packet=dict(sections["packet"], histories={}))
    with pytest.raises(ValueError):
        link(audited=digest("changed review"))
    # A separately valid plan with roles exchanged and the same two digests
    # cannot be linked to the old packet even if all pins are refreshed.
    other = deepcopy(inputs()[0])
    for basis in ("positions", "gpu_hours"):
        r = other["roster"][basis]["45"]
        r["candidate"], r["control"] = r["control"], r["candidate"]
    swapped = plan.prepare(**other)
    alternative = dict(record, plan=digest(swapped))
    with pytest.raises(ValueError):
        link(plan_input=swapped, item=alternative, pin=digest(swapped), freeze=digest(alternative))

    changed = deepcopy(witness)
    changed["serving"][cp][key][0][0] += 1
    called = []
    with pytest.raises(ValueError, match="archive verification failed"):
        verify(lambda *keys: called.append(keys), blind=changed)
    with pytest.raises(ValueError):
        verify(lambda *keys: called.append(keys), blob=dict(record, completed_at=START))
    assert not called

    def different(*keys):
        routing, pred, scores = reader(*keys)
        # Same argmax and a valid distribution with different probabilities.
        scores[1] -= 1
        return routing, pred, scores.log_softmax(-1)

    with pytest.raises(ValueError):
        verify(different)
    with pytest.raises(ValueError, match="^blind archive verification failed$"):
        verify(lambda *keys: (_ for _ in ()).throw(RuntimeError("sensitive path")))
