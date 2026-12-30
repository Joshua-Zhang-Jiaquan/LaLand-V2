"""Synthetic comparison receipts only. No reference checkpoint or GPU access."""

from copy import deepcopy
from io import BytesIO

import pytest

from benchmark_adapters import compare as c
from benchmark_adapters.reference import predict_reference
from benchmark_adapters.render import canonical, digest
from evaluation.tests.test_decision import training
from .test_reference import SNAPSHOT, ToyReference, invocation


def proposal(kwargs):
    token = kwargs["encoder"].tokenizer_sha256
    roles = dict(qwen=dict(snapshot=SNAPSHOT, tokenizer=token))
    for role in ("candidate", "hybrid"):
        t = training(role == "candidate")
        roles[role] = dict(training=t, checkpoint=t["checkpoint"], tokenizer=token)
    return dict(
        protocol="paired-export-v1",
        fixture=True,
        track="base",
        kind="internal",
        roles=roles,
        basis="gpu_hours",
        bands=[0.0, 0.5, 1.0],
        efficient="hybrid",
        device="cpu",
        registry=kwargs["trusted_sha256"],
        export_sha256=kwargs["prepared"]["export_sha256"],
        suite=kwargs["variant"].suite,
    )


def records():
    kwargs, raw, keys = invocation("babilong")
    plan = proposal(kwargs)
    grade = {k: kwargs[k] for k in ("registry", "trusted_sha256", "variant", "prepared")}
    out = {}
    for batch in (1, 8):
        ref = predict_reference(ToyReference(), **dict(kwargs, batch=batch))
        for name in plan["roles"]:
            pred = deepcopy(ref)
            if name != "qwen":
                for k in ("model", "revision", "fixture", "gpus"):
                    pred.pop(k)
                pred["checkpoint"] = plan["roles"][name]["checkpoint"]
            if name == "hybrid":
                pred["predictions"][0]["text"] = "incorrect"
            out[name, batch] = c.grade_cell(
                pred, **grade, requests=BytesIO(raw), targets=BytesIO(keys)
            )
    return plan, out


def report(plan, cells):
    return c.review(
        cells,
        plan=plan,
        trusted_sha256=c.evidence_digest(plan),
        attestations={k: c.evidence_digest(v) for k, v in cells.items()},
    )


def test_disjoint_reference_and_matched_baseline():
    plan, cells = records()
    result = report(plan, cells)
    assert result["missing"] == [] and result["batch_disagreements"] == []
    assert result["training"]["hybrid"]["matched"] is True
    assert len(result["costs_and_scores"]) == 6
    assert all(x["gpu_seconds_per_full_credit"] is None for x in result["costs_and_scores"])
    assert all(x["ci95"] is None for x in result["paired"])  # shared synthetic source
    gains = {x["baseline"]: x["estimate"] for x in result["paired"]}
    assert gains == {"qwen": 0.0, "hybrid": pytest.approx(1 / 9)}
    cells.pop(("qwen", 1))
    cells["candidate", 8]["answers_sha256"] = "7" * 64
    update = report(plan, cells)
    assert update["missing"] == [dict(role="qwen", batch=1)] and update["batch_disagreements"] == [
        "candidate"
    ]


def test_mismatched_identity_budget_and_attestation():
    plan, cells = records()
    for patch in (
        dict(track="post"),
        dict(reference=SNAPSHOT),
        dict(tokenizer="9" * 64),
        dict(export_sha256="9" * 64),
        dict(batch=1),
        dict(device="changed"),
    ):
        bad = deepcopy(cells)
        bad["candidate", 8].update(patch)
        with pytest.raises(ValueError):
            report(plan, bad)
    tampered = deepcopy(plan)
    tampered["roles"]["hybrid"]["training"]["hours"] = 103.0
    with pytest.raises(ValueError, match="budgets"):
        report(tampered, cells)
    with pytest.raises(ValueError, match="changed graded"):
        c.review(
            cells,
            plan=plan,
            trusted_sha256=c.evidence_digest(plan),
            attestations={k: "5" * 64 for k in cells},
        )
    with pytest.raises(ValueError, match="untrusted"):
        c.review(cells, plan=plan, trusted_sha256="0" * 64, attestations={})


def test_post_training_requires_common_recipe_distinct_bases():
    plan, cells = records()
    plan["track"] = "post"
    plan["roles"]["qwen"]["snapshot"] = dict(
        SNAPSHOT, model=SNAPSHOT["model"].removesuffix("-Base")
    )
    for key in ("candidate", "hybrid"):
        role = plan["roles"][key]
        role["post_training"] = dict(
            base_checkpoint=role["checkpoint"], tokens=128, protocol="d" * 64, data="e" * 64
        )
        role["checkpoint"] = c.evidence_digest(key)
    assert c._models(plan)["hybrid"]["matched"]
    plan["roles"]["candidate"]["post_training"]["data"] = "f" * 64
    with pytest.raises(ValueError, match="post"):
        c._models(plan)


def official_packet(pred):
    p = pred["pin"]
    packet = dict(
        prediction_sha256=c.evidence_digest(pred),
        scorer_sha256=p["scorer_sha256"],
        revision=p["scorer"]["revision"],
        export_sha256=p["export_sha256"],
        items=[dict(id=item["id"], credit=0.5) for item in pred["predictions"]],
        official={"mock_metric": 4.2},
    )
    for key in (
        "scorer_environment_sha256",
        "scorer_config_sha256",
        "grading_rules_sha256",
        "targets_sha256",
    ):
        packet[key] = p["protocol"][key]
    if p["mode"] == "isolated_code":
        packet["runner"] = dict(
            image_sha256=p["runner_sha256"],
            network=False,
            read_only=True,
            non_root=True,
            isolated=True,
        )
    return packet


def test_independent_scorer_and_environment():
    kwargs, raw, targets = invocation("babilong")
    pred = predict_reference(ToyReference(), **kwargs)
    packet = official_packet(pred)

    def grade(raw_score):
        return c.grade_cell(
            pred,
            requests=BytesIO(raw),
            targets=BytesIO(targets),
            official_bytes=raw_score,
            official_sha256=digest(raw_score),
            **{k: kwargs[k] for k in ("registry", "trusted_sha256", "variant", "prepared")},
        )

    out = grade(canonical(packet))
    assert out["mean_credit"] == 0.5 and out["official"] == {"mock_metric": 4.2}
    assert out["full_credit"] == 0 and out["kind"] == "external"
    with pytest.raises(ValueError, match="environment or keys"):
        grade(canonical(dict(packet, scorer_environment_sha256="e" * 64)))


@pytest.mark.parametrize("suite", ["arc_easy", "babilong", "humaneval_plus"])
def test_fresh_official_receipt_cannot_bypass_worker_checks(suite):
    kwargs, raw, targets = invocation(suite)
    original = predict_reference(ToyReference(), **kwargs)
    spec = original["pin"]

    def grade(patch, *, external=True):
        pred = deepcopy(original)
        pred["predictions"][0].update(patch)
        options = {k: kwargs[k] for k in ("registry", "trusted_sha256", "variant", "prepared")}
        if external:
            # Recompute both commitments after the worker error, ruling out a stale digest.
            data = canonical(official_packet(pred))
            options.update(official_bytes=data, official_sha256=digest(data))
        return c.grade_cell(pred, requests=BytesIO(raw), targets=BytesIO(targets), **options)

    if spec["mode"] == "choice":
        # A tie goes to the first label even when another has an identical score.
        valid = dict(choice=0, text=" A", nll=[0, 0, 2, 3])
        broken = [
            dict(valid, choice=1, text=" B"),
            dict(valid, nll=[1, 0, 2, 3]),
            dict(valid, choice=False),
            dict(valid, text=" B"),
            dict(valid, nll=[0, 1]),
            dict(valid, nll=[False, 0, 2, 3]),
            dict(valid, nll=[-1, 0, 2, 3]),
        ]
    else:
        limit = spec["limit"]
        valid = dict(tokens=limit, eos=False)
        broken = [
            dict(tokens=limit + 1, eos=False),
            dict(tokens=limit, eos=True),
            dict(tokens=limit - 1, eos=False),
            dict(tokens=-1),
            dict(tokens=0, eos=True, text="invalid"),
            dict(tokens=True),
            dict(eos=1),
            dict(text=None),
        ]
        if spec["mode"] != "isolated_code":
            # A NaN cannot be serialized into a canonical official receipt.
            with pytest.raises(ValueError, match="generation stop"):
                grade(dict(tokens=float("nan")), external=False)
    assert grade(valid)["mean_credit"] == 0.5
    for patch in [*broken, dict(request="0" * 64)]:
        with pytest.raises(
            ValueError, match="choice decision|conditional NLL|generation stop|prediction mismatch"
        ):
            grade(patch)
        if spec["mode"] != "isolated_code":
            with pytest.raises(ValueError):
                grade(patch, external=False)


def test_multidevice_accounting_is_per_real_request():
    # Scalars are fixtures for the arithmetic, not real timings.
    info = dict(
        batch=8,
        device="synthetic-H100",
        gpus=3,
        pin=dict(count=9),
        timings=[dict(prompt=40, seconds=0.5, batch=8), dict(prompt=64, seconds=1.0, batch=1)],
    )
    width = dict(min_prompt=40, max_prompt=64)
    data = c._time_summary(info, 3, width)
    assert data["gpu_seconds_per_request"] == pytest.approx(0.5)
    assert data["gpu_seconds_per_full_credit"] == pytest.approx(1.5)
    assert data["p50_seconds"] == 0.5 and data["actual_batches"] == {"1": 1, "8": 1}
    assert c._time_summary(info, 0, width)["gpu_seconds_per_full_credit"] is None
    with pytest.raises(ValueError, match="coverage"):
        c._time_summary(dict(info, pin=dict(count=10)), 3, width)


def test_cluster_draws_keep_repeated_queries_together():
    def cell(a, b):
        return {
            "scores": {
                str(i): dict(cluster="x" if i < 10 else "y", credit=a if i < 10 else b)
                for i in range(11)
            }
        }

    result = c._paired(cell(1, 0), cell(0, 1))
    assert result == {"clusters": 2, "estimate": pytest.approx(9 / 11), "ci95": [-1.0, 1.0]}
