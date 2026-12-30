"""Review a single predeclared benchmark variant across models and batches.

Only aggregate output from review is intended for disclosure. Individual cells
contain private scores and sampling IDs, even after dropping raw predictions.
"""

from collections import Counter
import math

import numpy as np

from benchmarks.verify import check
from evaluation.benchmark import import_scores as _legacy_receipt
from evaluation.decision import training_match
from evaluation.long_context import digest as evidence_digest

from .protocol import _read, _records, _validate_prediction, private_credits, verify_release
from .reference import reference_pin
from .execution import SCOPE
from .render import fingerprint

FAMILIES = ("dense", "window", "linear", "sparse", "hybrid", "single_pass")
BATCHES = (1, 8)


def _external(prediction, requests, targets, raw, trusted):
    spec = prediction["pin"]
    # The base importer verifies item coverage, runner isolation for code,
    # prediction identity, source revision and the primary scorer digest.
    # Retain only the scorer metrics. The frozen importer assumes a single device.
    official = _legacy_receipt(prediction, raw, receipt_sha256=trusted)["official"]
    packet = _read(raw)
    p = spec["protocol"]
    for k in (
        "scorer_environment_sha256",
        "grading_rules_sha256",
        "scorer_config_sha256",
        "targets_sha256",
    ):
        check(packet.get(k) == p[k], "mismatched scorer environment or keys")
    by_id = {item["id"]: item for item in prediction["predictions"]}
    points = {item["id"]: item["credit"] for item in packet["items"]}
    results = []
    for req, key in _records(requests, targets, spec):
        _validate_prediction(req, by_id.get(req["id"]), spec)
        check(req["id"] in points, "unmatched official grade")
        results.append(dict(id=req["id"], cluster=key["cluster"], credit=points[req["id"]]))
    return {
        "kind": "external",
        "metric": "normalized_credit",
        "items": results,
        "official": official,
    }


def _time_summary(prediction, correct, enc):
    batch = prediction["batch"]
    check(type(batch) is int and batch in BATCHES, "unknown batch")
    fixture = prediction["device"] == "cpu"
    gpus = prediction.get("gpus", 0 if fixture else 1)
    check(
        type(gpus) is int
        and 0 <= gpus <= 32
        and (gpus == 0 if fixture else gpus > 0 and "H100" in prediction["device"]),
        "invalid hardware count",
    )
    measured = []
    hist = Counter()
    elapsed = 0.0
    for timing in prediction["timings"]:
        b, width, sec = (timing[k] for k in ("batch", "prompt", "seconds"))
        check(
            type(b) is int
            and 0 < b <= batch
            and type(width) is int
            and enc["min_prompt"] <= width <= enc["max_prompt"]
            and type(sec) in (float, int)
            and math.isfinite(sec)
            and sec > 0,
            "invalid timing cell",
        )
        elapsed += sec
        hist[b] += 1
        measured.extend([sec] * b)
    n = prediction["pin"]["count"]
    check(len(measured) == n and math.isfinite(elapsed), "incomplete timing coverage")
    # All requests in an unpadded batch experience its entire completion latency.
    median, tail = np.quantile(measured, [0.50, 0.95])
    check(math.isfinite(elapsed * gpus), "nonfinite device time")
    return dict(
        count=n,
        gpus=gpus,
        actual_batches={str(k): v for k, v in sorted(hist.items())},
        p50_seconds=float(median) if gpus else None,
        p95_seconds=float(tail) if gpus else None,
        gpu_seconds_per_request=elapsed * gpus / n if gpus else None,
        gpu_seconds_per_full_credit=elapsed * gpus / correct if gpus and correct else None,
    )


def grade_cell(
    prediction,
    *,
    registry,
    trusted_sha256,
    variant,
    prepared,
    requests,
    targets,
    official_bytes=None,
    official_sha256=None,
):
    """Bind one independently reviewed private result to its complete request and key streams."""
    spec = verify_release(variant, prepared, registry=registry, trusted_sha256=trusted_sha256)
    protocol = spec["protocol"]
    check(
        prediction["pin"] == spec
        and prediction["registry"] == trusted_sha256
        and prediction["track"] == protocol["track"]
        and prediction["tokenizer"] == prepared["tokenizer_sha256"]
        and type(prediction["eos"]) is int
        and prediction["eos"] == prepared["eos"]
        and fingerprint(prediction["checkpoint"]),
        "unmatched execution contract",
    )
    # Earlier CPU fixtures have no timing scope. Real costs require the common clock.
    cpu = prediction["device"] == "cpu"
    check(
        prediction.get("fixture", cpu) is cpu
        and (
            cpu
            or (
                prediction.get("timing_scope") == SCOPE
                and "gpus" in prediction
                and prediction.get("fixture") is False
            )
        ),
        "unmatched timing scope",
    )
    check((official_bytes is None) == (official_sha256 is None), "missing scorer commitment")
    if official_bytes is None:
        score = private_credits(prediction, spec=spec, requests=requests, targets=targets)
    else:
        score = _external(prediction, requests, targets, official_bytes, official_sha256)
    values = score.pop("items")
    inventory = {v["id"]: v for v in values}
    check(len(inventory) == len(values) == spec["count"], "incomplete score inventory")
    correct = sum(row["credit"] == 1 for row in values)
    summary = _time_summary(prediction, correct, prepared)
    info = {
        k: prediction[k]
        for k in (
            "track",
            "checkpoint",
            "registry",
            "tokenizer",
            "batch",
            "device",
            "post_training",
        )
    }
    answers = sorted((v["id"], v["text"]) for v in prediction["predictions"])
    reference = {k: prediction.get(k) for k in ("model", "revision", "checkpoint")}
    if prediction.get("model") is not None:
        check(
            reference == reference_pin(protocol["references"], info["track"])
            and info["tokenizer"] == protocol["reference_tokenizer_sha256"]
            and prediction.get("fixture") is (summary["gpus"] == 0)
            and "gpus" in prediction,
            "reference attestation",
        )
    else:
        check(summary["gpus"] <= 1, "unexpected multi-device internal model")
    return dict(
        **info,
        **score,
        suite=spec["id"],
        split=spec["split"],
        reference=reference if prediction.get("model") is not None else None,
        export_sha256=spec["export_sha256"],
        official_sha256=official_sha256,
        prediction_sha256=evidence_digest(prediction),
        answers_sha256=evidence_digest(answers),
        scores=inventory,
        timing=summary,
        full_credit=correct,
        mean_credit=sum(x["credit"] for x in values) / len(values),
    )


def _paired(candidate, baseline):
    """Paired cluster bootstrap of a per-item mean. Keep repeated queries together."""
    a, b = candidate["scores"], baseline["scores"]
    check(a.keys() == b.keys() and a, "unpaired score inventory")
    groups = {}
    for key in sorted(a):
        check(a[key]["cluster"] == b[key]["cluster"], "unpaired sampling unit")
        total, n = groups.get(a[key]["cluster"], (0.0, 0))
        groups[a[key]["cluster"]] = total + a[key]["credit"] - b[key]["credit"], n + 1
    delta, n = np.asarray([groups[k] for k in sorted(groups)], dtype=np.float64).T
    estimate = float(delta.sum() / n.sum())
    if len(groups) < 2:
        return dict(clusters=len(groups), estimate=estimate, ci95=None)
    rng = np.random.default_rng(2027)
    draws = np.empty(10000)
    block = max(1, (2**18) // len(groups))
    for start in range(0, len(draws), block):
        part = draws[start : start + block]
        indexes = rng.integers(len(groups), size=(len(part), len(groups)), dtype=np.int32)
        part[:] = delta[indexes].sum(1) / n[indexes].sum(1)
    return dict(
        clusters=len(groups), estimate=estimate, ci95=np.quantile(draws, [0.025, 0.975]).tolist()
    )


def _models(plan):
    roles = plan["roles"]
    controls = set(roles) - {"candidate", "qwen"}
    check(
        {"candidate", "qwen"} <= set(roles)
        and controls <= set(FAMILIES)
        and plan["efficient"] in controls
        and plan["track"] in ("base", "post"),
        "predeclare candidate, efficient baseline and external reference",
    )
    reference_pin({plan["track"]: roles["qwen"]["snapshot"]}, plan["track"])
    ids = [roles["qwen"]["snapshot"]["checkpoint"]]
    candidate = roles["candidate"]
    matches = {}
    for name in ["candidate", *sorted(controls)]:
        role = roles[name]
        post = role.get("post_training")
        receipt = role["training"]
        check(
            fingerprint(role["checkpoint"]) and role["tokenizer"] == candidate["tokenizer"],
            "unmatched internal model",
        )
        ids.append(role["checkpoint"])
        if plan["track"] == "base":
            check(post is None and role["checkpoint"] == receipt["checkpoint"], "base identity")
        else:
            check(
                isinstance(post, dict)
                and all(fingerprint(post.get(k)) for k in ("base_checkpoint", "protocol", "data"))
                and post["base_checkpoint"] == receipt["checkpoint"] != role["checkpoint"]
                and type(post["tokens"]) is int
                and post["tokens"] > 0
                and all(
                    post[k] == candidate["post_training"][k] for k in ("tokens", "protocol", "data")
                ),
                "unmatched post-training",
            )
        if name != "candidate":
            matches[name] = training_match(
                candidate["training"], receipt, plan["basis"], plan["bands"]
            )
            check(matches[name]["matched"], "unmatched training budgets")
    check(len(ids) == len(set(ids)), "checkpoint reuse")
    return matches


def review(cells, *, plan, trusted_sha256, attestations):
    """Review one declared suite/task/budget. No automatic promotion or cross-suite pooling.

    An independent auditor supplies each cell digest after scoring. The plan and
    its digest must have been frozen before evaluating any case.
    """
    check(
        evidence_digest(plan) == trusted_sha256
        and plan["protocol"] == "paired-export-v1"
        and plan["kind"] in ("internal", "external")
        and type(plan["fixture"]) is bool
        and all(fingerprint(plan[k]) for k in ("registry", "export_sha256")),
        "untrusted plan",
    )
    matches = _models(plan)
    expected = {(r, b) for r in plan["roles"] for b in BATCHES}
    check(set(cells) == set(attestations) <= expected, "unexpected role, batch or receipt")
    for (role, batch), c in cells.items():
        check(evidence_digest(c) == attestations[role, batch], "changed graded result")
        check(
            all(c[k] == plan[k] for k in ("track", "registry", "export_sha256", "kind", "suite"))
            and c["batch"] == batch
            and c["device"] == plan["device"]
            and (c["device"] == "cpu") == plan["fixture"],
            "unmatched panel",
        )
        identity = plan["roles"][role]
        check(c["tokenizer"] == identity["tokenizer"], "unmatched tokenizer")
        if role == "qwen":
            check(
                c["reference"] == identity["snapshot"]
                and c["checkpoint"] == identity["snapshot"]["checkpoint"],
                "unmatched reference",
            )
        else:
            check(
                c["reference"] is None
                and c["checkpoint"] == identity["checkpoint"]
                and c["post_training"] == identity.get("post_training"),
                "unmatched candidate or control",
            )
    result = dict(
        suite=plan["suite"],
        track=plan["track"],
        basis=plan["basis"],
        kind=plan["kind"],
        fixture=plan["fixture"],
        efficient=plan["efficient"],
        missing=[dict(role=r, batch=b) for r, b in sorted(expected - set(cells))],
        costs_and_scores=[],
        paired=[],
        batch_disagreements=[],
        training=matches,
    )
    for (role, batch), cell in sorted(cells.items()):
        result["costs_and_scores"].append(
            dict(
                role=role,
                batch=batch,
                split=cell["split"],
                metric=cell["metric"],
                mean_credit=cell["mean_credit"],
                official=cell.get("official"),
                full_credit=cell["full_credit"],
                **cell["timing"],
            )
        )
        other = cells.get((role, 1))
        if batch == 8 and other and cell["answers_sha256"] != other["answers_sha256"]:
            result["batch_disagreements"].append(role)
        a = cells.get(("candidate", batch))
        if role != "candidate" and a:
            check(
                cell["metric"] == a["metric"] and cell["split"] == a["split"],
                "paired metric or split mismatch",
            )
            result["paired"].append(dict(batch=batch, baseline=role, **_paired(a, cell)))
    return result
