"""Verify a pre-authorized private export. This module cannot issue a release."""

import hashlib
from itertools import zip_longest
import json
import math
import unicodedata

from benchmarks.verify import check
from .render import CHOICE, CODE, SOURCE_SHA256, canonical, digest, fingerprint, source, text

ARCHIVE_DIGESTS = (
    "selection_sha256",
    "contamination_sha256",
    "exclusions_sha256",
    "scorer_environment_sha256",
    "scorer_config_sha256",
    "grading_rules_sha256",
)
ENCODER_FIELDS = ("text_vocab", "eos", "context", "min_prompt", "max_prompt", "max_total")


def _read(blob):
    def unique(pairs):
        check(len(dict(pairs)) == len(pairs), "duplicate key")
        return dict(pairs)

    obj = json.loads(blob, object_pairs_hook=unique)
    check(type(obj) is dict, "record required")
    return obj


def verify_release(variant, prepared, *, registry, trusted_sha256):
    """Resolve one authorized export in the reviewed registry, binding both blind streams.

    The independent release authority must provide trusted_sha256 out of band. A digest
    by itself proves integrity only. Metadata-only and prepared receipts always fail.
    """
    from evaluation.benchmark import export_pin

    check(
        type(registry) is bytes
        and fingerprint(trusted_sha256)
        and digest(registry) == trusted_sha256,
        "untrusted release bytes",
    )
    lock = _read(registry)
    check(lock.get("state") == "locked" and lock.get("version") == 1, "independent lock required")
    check(
        prepared["state"] == "prepared"
        and prepared["metadata_sha256"] == SOURCE_SHA256
        and prepared["template_sha256"] == digest(variant.template)
        and prepared["suite"] == variant.suite
        and prepared["split"] == source(variant.suite)["split"],
        "wrong prepared export",
    )
    spec = export_pin(registry, trusted_sha256, variant.suite, prepared["export_sha256"])
    for k, v in source(variant.suite).items():
        if k not in ("expected_rows", "count", "template_sha256", "export_sha256"):
            check(spec.get(k) == v, f"changed pinned {k}")
    check(
        all(spec[k] == prepared[k] for k in ("template_sha256", "export_sha256", "count")),
        "prepared inventory changed",
    )
    protocol = spec.get("protocol")
    check(
        type(protocol) is dict and protocol.get("name") == "internal-zero-shot-v1",
        "missing execution protocol",
    )
    check(all(fingerprint(protocol.get(k)) for k in ARCHIVE_DIGESTS), "unfrozen scoring or audit")
    check(
        protocol.get("ledger") == SOURCE_SHA256
        and protocol.get("track") in ("base", "post")
        and protocol.get("targets_sha256") == prepared["targets_sha256"]
        and fingerprint(prepared["targets_sha256"])
        and protocol.get("clusters") == prepared["clusters"]
        and type(protocol["clusters"]) is int
        and 0 < protocol["clusters"] <= spec["count"],
        "target inventory or track",
    )
    n, excluded = protocol.get("source_rows"), protocol.get("excluded_rows")
    check(
        type(n) is int
        and type(excluded) is int
        and excluded >= 0
        and n == spec["count"] + excluded,
        "source coverage",
    )
    if "expected_rows" in source(variant.suite):
        check(n == source(variant.suite)["expected_rows"], "wrong native source size")
    if variant.suite == "math_500":
        check(n == 500 and not excluded, "MATH-500 source required")
    if variant.suite == CODE:
        check(fingerprint(spec.get("runner_sha256")), "independent isolated runner required")
    enc = protocol.get("encoders", {}).get(prepared["tokenizer_sha256"])
    check(enc == {k: prepared[k] for k in ENCODER_FIELDS}, "unfrozen tokenization or capacity")
    check(
        0 < enc["min_prompt"] <= enc["max_prompt"] < enc["max_total"] <= enc["context"],
        "invalid model capacity",
    )
    return spec


def _normalized(value):
    return " ".join(unicodedata.normalize("NFKC", value).split())


def _validate_prediction(row, result, pin):
    """Check the worker's decision or stop record independently of targets and credits."""
    check(
        result is not None
        and result.get("id") == row["id"]
        and result.get("request") == _request_digest(row),
        "prediction mismatch",
    )
    if pin["id"] in CHOICE:
        labels, scores = row["choices"], result.get("nll")
        check(
            type(scores) is list
            and len(scores) == len(labels) >= 2
            and all(type(x) in (int, float) and math.isfinite(x) and x >= 0 for x in scores),
            "invalid conditional NLL",
        )
        winner = min(range(len(labels)), key=scores.__getitem__)
        check(
            type(result.get("choice")) is int
            and result["choice"] == winner
            and result.get("text") == labels[winner],
            "inconsistent choice decision",
        )
        return
    check(
        type(result.get("text")) is str
        and type(result.get("tokens")) is int
        and type(result.get("eos")) is bool
        and 0 <= result["tokens"] <= pin["limit"]
        and (result["tokens"] < pin["limit"]) == result["eos"]
        and (result["tokens"] or not result["text"]),
        "invalid generation stop",
    )


def _credit(row, target, result, pin):
    check(pin["id"] != CODE, "HumanEval+ requires the independent isolated runner")
    if pin["id"] in CHOICE:
        gold = target["answer_index"]
        check(type(gold) is int and 0 <= gold < len(row["choices"]), "invalid answer index")
        return int(result["choice"] == gold)
    answers = target["references"]
    check(type(answers) is list and answers and all(map(text, answers)), "missing target")
    # A deliberately strict internal smoke metric. It has no task-specific alias inference,
    # partial credit, arithmetic parsing, retrieval substring matching or summarization metric.
    return int(_normalized(result["text"]) in {_normalized(x) for x in answers})


def _request_digest(request):
    # Must equal evaluation.benchmark._encode's fingerprint including default JSON escaping.
    value = [request["suite"], request["id"], request["prompt"], request.get("choices", [])]
    return digest(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    )


def _records(requests, targets, spec):
    hashes = [hashlib.sha256(), hashlib.sha256()]
    seen, ids, clusters = set(), set(), set()
    for a, b in zip_longest(requests, targets):
        check(type(a) is bytes and type(b) is bytes, "unpaired grading rows")
        hashes[0].update(a)
        hashes[1].update(b)
        row, target = _read(a), _read(b)
        key = row["id"]
        check(
            row["suite"] == target["suite"] == spec["id"]
            and key == target["id"]
            and fingerprint(key)
            and key not in seen
            and text(target["source_id"])
            and target["source_id"] not in ids
            and text(target["cluster"]),
            "unpaired or duplicate item",
        )
        seen.add(key)
        ids.add(target["source_id"])
        clusters.add(target["cluster"])
        yield row, target
    check(
        hashes[0].hexdigest() == spec["export_sha256"]
        and hashes[1].hexdigest() == spec["protocol"]["targets_sha256"]
        and len(seen) == spec["count"]
        and len(clusters) == spec["protocol"]["clusters"],
        "changed prompt or target stream",
    )


def private_credits(prediction, *, spec, requests, targets):
    """Independent internal checks. Only return after the complete streams match the pins.

    Rewind both independently verified private streams before each invocation.
    Use the external pinned scorer for official metrics, including all code evaluation.
    """
    check(
        prediction["pin"] == spec and prediction["track"] == spec["protocol"]["track"],
        "unexpected export or track",
    )
    results = {p["id"]: p for p in prediction["predictions"]}
    check(len(results) == len(prediction["predictions"]) == spec["count"], "incomplete predictions")
    credits = []
    for row, target in _records(requests, targets, spec):
        item = results.pop(row["id"], None)
        _validate_prediction(row, item, spec)
        credits.append(
            {
                "id": row["id"],
                "cluster": target["cluster"],
                "credit": _credit(row, target, item, spec),
            }
        )
    check(not results, "extra predictions")
    metric = "literal_label_accuracy" if spec["id"] in CHOICE else "normalized_exact_answer"
    return {"kind": "internal", "metric": metric, "items": credits}
