"""Generated training records and model templates. No benchmark exports or grades."""

from copy import deepcopy

import pytest

from benchmark_adapters.render import source
from benchmark_review import lineage, preflight as long
from confirmation import contract, selection
from confirmation.tests.test_review import fixture
from evaluation import decision
from evaluation.long_context import digest
from short_review import preflight as short


def generated(stage):
    # Project the synthetic confirmation fixture onto its training records only.
    fake = fixture(stage)
    upstream = {k: v for k, v in fake["lock"].items() if k not in contract.PRIVATE_PINS}
    handoff = fake["previous"] or selection.score(
        fake["nominees"], expected_sha256=upstream["shortlist"]
    )
    final = {
        str(row["seed"]): {r: deepcopy(row[r]["training"]) for r in contract.ROLES}
        for row in fake["comparisons"]["positions"]
    }
    cost = deepcopy(final)
    transfer = stage == "transfer"
    api = short if transfer else long
    basis, track = ("gpu_hours", "post") if transfer else ("positions", "base")
    refs = {
        k: dict(
            model="Qwen/Qwen3.5-35B-A3B" + ("-Base" if k == "base" else ""),
            revision=digest(k)[:40],
            checkpoint=digest(["reference", k]),
        )
        for k in ("base", "post")
    }
    intent = dict(
        protocol=api.VERSION,
        analysis=api.analysis_id(),
        upstream=contract.intent_id(upstream),
        basis=basis,
        track=track,
        device="cpu",
        fixture=True,
        kind="internal",
        minimum_clusters=2,
        controls=dict(hybrid=upstream["control"]),
        control="hybrid",
        efficient="hybrid",
        reference=dict(snapshot=refs[track], tokenizer=digest("reference-tokenizer")),
    )
    if transfer:
        for role, row in cost["45"].items():
            final["45"][role]["hours"] = 105.0
            row.update(
                step=11752,
                positions=decision.exposure(11752)["positions"],
                executed_flops=row["executed_flops"] * 0.98,
                checkpoint=digest([role, "crossing"]),
            )
            cp = next(
                c
                for c in fake["histories"]["45"]["crossing"]["checkpoints"]
                if c["id"] == row["run_id"]
            )
            cp.update(step=row["step"], positions=row["positions"], sha256=row["checkpoint"])
        intent["controls"]["linear"] = digest("linear")
        intent.update(
            references=refs,
            coverage="full_split",
            templates={n: digest(n) for n in short.SUITES},
            counts={
                n: [500 if n == "math_500" else source(n).get("expected_rows", 6), 0]
                for n in short.SUITES
            },
            post_training=dict(tokens=500, protocol=digest("post"), data=digest("data")),
        )
    else:
        intent.update(
            suite="babilong",
            pairing="same_sources",
            caps=[1024],
            strata=[dict(task="generated", language="en", template=digest("task"))],
        )
    training = dict(
        upstream=intent["upstream"],
        records=dict(positions=final, gpu_hours=cost),
        histories=fake["histories"],
    )
    templates = dict(upstream=intent["upstream"], basis=basis, track=track, roles={})
    for key, pair in training["records"][basis].items():
        roster = templates["roles"][key] = dict(
            qwen=deepcopy(intent["reference"]), candidate={}, hybrid={}
        )
        if transfer:
            extra = dict(
                pair["control"],
                run_id="extra",
                variant=digest("linear"),
                checkpoint=digest("extra"),
                cost_trace=digest("trace"),
            )
            roster["linear"] = dict(training=extra)
            for role, receipt in (
                ("candidate", pair["candidate"]),
                ("hybrid", pair["control"]),
                ("linear", extra),
            ):
                roster[role].update(
                    checkpoint=digest(["post", role]),
                    post_training=dict(
                        base_checkpoint=receipt["checkpoint"], **intent["post_training"]
                    ),
                )
    return dict(
        intent=intent,
        registered=digest(intent),
        upstream=upstream,
        handoff=handoff,
        training=training,
        expected_training=digest(training),
        templates=templates,
        expected_templates=digest(templates),
    )


@pytest.fixture(scope="module")
def transfer():
    return generated("transfer")


def test_three_seed_terminal_and_same_step_cost():
    args = generated("confirmation")
    result = lineage.derive(**args)
    assert result["training_review"] == args["expected_training"]
    assert set(result["models"]) == {"42", "43", "44"}
    for seed, group in result["models"].items():
        for arm, name in (("candidate", "candidate"), ("control", "hybrid")):
            t = args["training"]["records"]["positions"][seed][arm]
            assert group[name] == dict(
                checkpoint=t["checkpoint"], training=t, tokenizer=args["upstream"]["tokenizer"]
            )
    assert result["checkpoints"] == long.checkpoint_pin(
        args["intent"], args["expected_training"], result["models"]
    )


def test_transfer_crossing_extra_control_and_post(transfer):
    result = lineage.derive(**transfer)
    group = result["models"]["45"]
    assert set(group) == {"candidate", "hybrid", "linear", "qwen"}
    for role in ("candidate", "hybrid", "linear"):
        model = group[role]
        assert model["training"]["step"] == 11752
        assert (
            model["checkpoint"]
            != model["post_training"]["base_checkpoint"]
            == model["training"]["checkpoint"]
        )
    assert result["checkpoints"] == short.checkpoint_pin(
        transfer["intent"], transfer["expected_training"], result["models"]
    )


@pytest.mark.parametrize("field", ["training", "templates"])
def test_external_commitment_required(transfer, field):
    with pytest.raises(ValueError, match="approved training"):
        lineage.derive(**{**transfer, "expected_" + field: digest("replacement")})


@pytest.mark.parametrize("change", ["earlier", "crossing", "boundary", "gate", "seeds", "cases"])
def test_even_recommitted_training_must_replay(transfer, monkeypatch, change):
    packet = transfer["training"]
    history = packet["histories"]["45"]
    row = packet["records"]["positions"]["45"]["candidate"]
    if change == "earlier":
        monkeypatch.setitem(row, "source", digest("foreign nonselected source"))
    elif change == "crossing":
        monkeypatch.setitem(history["crossing"]["checkpoints"][0], "sha256", digest("replaced"))
    elif change == "boundary":
        shared = history["control"]["stages"][1]["checkpoint"]
        monkeypatch.setitem(history["candidate"]["stages"][1], "checkpoint", shared)
    elif change == "gate":
        monkeypatch.setitem(history["candidate"]["stages"][0]["development"], "promotion", False)
    elif change == "seeds":
        monkeypatch.delitem(packet["records"]["positions"], "45")
    else:
        monkeypatch.setitem(row, "memory", [])
    with pytest.raises(ValueError):
        lineage.derive(**dict(transfer, expected_training=digest(packet)))


@pytest.mark.parametrize("change", ["override", "extra", "post", "reference"])
def test_templates_cannot_redirect_weights(transfer, monkeypatch, change):
    roles = transfer["templates"]["roles"]["45"]
    if change == "override":
        monkeypatch.setitem(roles["candidate"], "training", roles["linear"]["training"])
    elif change == "extra":
        monkeypatch.setitem(roles["linear"]["training"], "order", digest("different order"))
    elif change == "post":
        monkeypatch.setitem(
            roles["candidate"]["post_training"], "base_checkpoint", digest("earlier")
        )
    else:
        monkeypatch.setitem(roles["qwen"]["snapshot"], "revision", "c" * 40)
    with pytest.raises(ValueError):
        lineage.derive(**dict(transfer, expected_templates=digest(transfer["templates"])))
