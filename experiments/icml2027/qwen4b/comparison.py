"""Preserve the paired comparison while binding the new reference and size limits."""

from benchmark_adapters.render import SOURCE_SHA256, fingerprint, source
from benchmarks.verify import EXPECTED, check
from confirmation_training.binding import bind
from evaluation.decision import digest
from iterative import comparison as previous
from iterative.comparison import CELLS, SUITES, NATIVE, EXTENDED, rope
from reference_audit import snapshot
from . import verify_snapshot

TEXT_PARAMETERS = 4_205_751_296


def preflight(lock, *, registered, folder):
    """Verify an independently approved protocol and its offline model files before scoring."""
    check(digest(lock) == registered and lock["version"] == "qwen4b-v1", "untrusted plan")
    check(lock["qwen"] == verify_snapshot(folder), "reference identity")
    check(
        fingerprint(lock["candidate"])
        and lock["candidate"] != lock["qwen"]["checkpoint"]
        and lock["candidate_tokenizer"] == snapshot.NEX
        and type(lock["candidate_parameters"]) is type(lock["qwen_parameters"]) is int
        and lock["qwen_parameters"] == TEXT_PARAMETERS
        and type(lock["hierarchy"]) is bool
        and 0
        < lock["candidate_parameters"]
        <= (2_000_000_000 if lock["hierarchy"] else 1_000_000_000),
        "need distinct, smaller candidate with registered tokenizer",
    )
    check(
        lock["source"] == SOURCE_SHA256
        and set(lock["panels"]) == SUITES
        and set(lock["workloads"]) == CELLS.keys()
        and all(fingerprint(v) for v in (*lock["panels"].values(), *lock["workloads"].values()))
        and all(
            fingerprint(lock[k])
            for k in (
                "prompts",
                "scorers",
                "exclusions",
                "output_limits",
                "contamination",
                "isolated_execution",
                "hardware",
                "loader",
            )
        ),
        "incomplete comparison lock",
    )
    for name in EXPECTED:
        source(name)
    for cap in (NATIVE, EXTENDED):
        probe = lock["validation"][str(cap)]
        check(
            digest(probe["rope"]) == digest(rope(cap))
            and type(probe["positions"]) is int
            and probe["positions"] == cap
            and probe["finite"] is True
            and probe["cache_parity"] is True
            and probe["loader"] == lock["loader"]
            and probe["checkpoint"] == lock["qwen"]["checkpoint"]
            and fingerprint(probe["receipt"]),
            "unverified reference runtime",
        )
    check(
        lock["validation"][str(NATIVE)]["receipt"] != lock["validation"][str(EXTENDED)]["receipt"],
        "require independent 524K validation",
    )


review = bind(previous.review, preflight=preflight)
