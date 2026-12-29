"""Full protocol variants and blinded input order."""

from contextlib import contextmanager
from copy import deepcopy
import json
import re

import pytest
from evaluation.long_context import digest
from claim_audit import protocol as p
from claim_audit.review import review
from .synthetic import build, reader


@pytest.mark.parametrize(("stage", "power"), (("transfer", False), ("confirmation", True)))
def test_end_to_end(stage, power):
    args, sections = build(stage, power)
    calls = []
    out = review(reader=reader(sections, calls), **args)
    assert calls == ["packet", "predictions", "targets"]
    assert out["fixture"] and out["review_required"] and out["stage"] == stage
    assert all(out["matching"].values())
    assert out["pairs"] == (3 if stage == "confirmation" else 1)
    assert out["interval"] == (
        "seed and stratified documents" if stage == "confirmation" else "documents only"
    )
    for basis in ("positions", "gpu_hours"):
        assert set(out["constructed_far"][basis]) == {"english", "chinese"}
        for part in out["constructed_far"][basis].values():
            assert part["min_gap"] > 262144
            assert part["net_exact"]["documents"] == 100
            assert part["net_exact"]["strata"] == 5
            assert part["net_exact"]["ci95"] == [1.0, 1.0]
            assert part["net_exact"]["draws"] == 10000
            a, b = part["rates"]["candidate"], part["rates"]["control"]
            assert a["exact"] == a["latest"] == a["unrelated_preserved"] == b["stale"] == 1
            assert a["first"] == a["removed"] == b["unrelated_preserved"] == 0
    for pair in out["serving"]["pairs"]:
        assert pair["power_complete"] is power and len(pair["cells"]) == 10
        row = next(x for x in pair["cells"] if (x["span"], x["batch"]) == (16384, 8))
        a, b = row["candidate"], row["efficient"]
        assert a["correct_per_batch"] == 4 and b["correct_per_batch"] == 0
        assert a["gpu_seconds_per_correct"] == pytest.approx(0.50)
        assert a["generation_gpu_seconds_per_correct"] == pytest.approx(0.25)
        assert b["gpu_seconds_per_correct"] is b["generation_gpu_seconds_per_correct"] is None
        assert a["board_watts"] == ({"p50": 300, "p95": 300} if power else None)
    raw = json.dumps(out, allow_nan=False)
    assert not re.search(r"[0-9a-f]{64}", raw)
    assert all(
        k not in raw
        for k in (
            '"source"',
            '"prompt"',
            '"run_id"',
            '"generated"',
            '"targets"',
            '"promotion"',
            '"approved"',
        )
    )


@pytest.fixture(scope="module")
def metadata():
    return build()[0]


@pytest.mark.parametrize("field", ["published", "registered", "expected", "sealed", "audited"])
def test_wrong_external_pin_rejects_before_access(metadata, field):
    args = deepcopy(metadata)
    args[field] = digest("unrelated")
    calls = []
    with pytest.raises(ValueError, match="rejected"):
        review(reader=reader({}, calls), **args)
    assert not calls


@pytest.mark.parametrize(
    "field",
    [
        "operator",
        "custodian",
        "declared_at",
        "sealed_at",
        "started_at",
        "completed_at",
        "reviewed_at",
        "timezone",
        "handoff",
        "proof",
        "width",
        "order",
        "grid",
        "fixture",
        "release",
        "efficient",
    ],
)
def test_malformed_chain_fails_even_when_rehashed(metadata, field):
    args = deepcopy(metadata)
    intent, seal, receipt = (args[k] for k in ("intent", "seal", "receipt"))
    if field == "operator":
        intent["operator"] = seal["custodian"]
    elif field == "custodian":
        seal["custodian"] = receipt["reviewer"]
    elif field == "declared_at":
        intent[field] = seal["sealed_at"]
    elif field == "sealed_at":
        seal[field] = receipt["started_at"]
    elif field in ("started_at", "completed_at", "reviewed_at"):
        receipt[field] = seal["sealed_at"]
    elif field == "timezone":
        receipt["reviewed_at"] = "2026-01-06T00:00:00+00:00"
    elif field == "handoff":
        args["handoff"]["approved_for_transfer"] = False
    elif field == "proof":
        receipt["outputs_sha256"] = None
    elif field == "width":
        intent["workloads"]["45"][0]["width"] = False
    elif field == "order":
        intent["workloads"]["45"].reverse()
    elif field == "grid":
        intent["workloads"]["45"][0]["seed"] += 1
    elif field == "fixture":
        intent["fixture"] = 1
    elif field == "release":
        intent["analysis"] = digest("other")
    elif field == "efficient":
        intent["efficient"]["source"] = digest("other")
    args["published"] = seal["published"] = digest(intent)
    args["sealed"] = receipt["sealed"] = digest(seal)
    args["audited"] = digest(receipt)
    calls = []
    with pytest.raises(ValueError, match="rejected"):
        review(reader=reader({}, calls), **args)
    assert calls == []


@pytest.mark.parametrize("mode", ["duplicate", "embedded", "nonfinite", "custody"])
def test_opaque_errors(metadata, mode):
    calls = []

    @contextmanager
    def corrupt(section):
        calls.append(section)
        if mode == "custody":
            raise OSError("private token or case identifier")
        yield dict(
            duplicate=b'{"x":1,"x":2}', embedded=b'{"expected":"x"}', nonfinite=b'{"x":NaN}'
        )[mode]

    with pytest.raises(ValueError, match="^private claim audit rejected$") as exc:
        review(reader=corrupt, **metadata)
    assert exc.value.__context__ is None and exc.value.__cause__ is None
    assert calls == ["packet"]


def test_case_free_registration(metadata):
    args = deepcopy(metadata)
    keep = {k: args[k] for k in ("published", "registered", "handoff")}
    public = {
        k: v
        for k, v in args["lock"].items()
        if k not in ("intent", "prompts", "language", "memory")
    }
    assert p.verify_intent(args["intent"], upstream=public, **keep) == (45,)
    with pytest.raises(ValueError):
        p.verify_intent(args["intent"], upstream=args["lock"], **keep)


def test_authentic_but_negative_evidence_remains_negative():
    from evaluation import serving
    from .synthetic import wire

    args, sections = build()
    packet = sections["packet"]
    # All distant candidate answers now miss. The control already has no intact hits.
    for basis in packet["comparisons"].values():
        arm = basis[0]["candidate"]
        blinded = sections["predictions"]["far"][arm["checkpoint"]]
        for r in arm["memory"]:
            if r["gap"] > 262144:
                r["exact"] = 0
                blinded[r["source"]]["generated"][0] = [0] * 4
    cell = packet["timings"]["45"]["candidate"][0]
    for sample in cell["samples"]:
        for name in (
            "request_seconds",
            "ttft",
            "prompt_seconds",
            "generation_seconds",
            "board_joules",
        ):
            sample[name] *= 1.31
    cell["summary"] = serving.summary(cell["samples"], 1, 256, 1, True)
    wire(args, sections)
    out = review(reader=reader(sections, []), **args)
    assert out["serving"]["within_budget"] is False
    for basis in out["constructed_far"].values():
        for row in basis.values():
            assert row["net_exact"]["candidate"]["ci95"] == [0.0, 0.0]
    assert out["review_required"]
