import json
from copy import deepcopy
from dataclasses import replace

import pytest

from confirmation_training import gates
from confirmation_schedule import plan
from long_training import contract as c
from transfer_readiness import protocol as dry
from transfer_training import registration as reg, calibration, confirmation, receipts
from .examples import build, d


@pytest.fixture(scope="module")
def test_data():
    with pytest.MonkeyPatch.context() as patch:
        yield build(patch)
    plan.order_id.cache_clear()


def test_complete_public_linkage_and_independent_permit_check(test_data, tmp_path):
    x = test_data
    a = x.registration.run("t23-latent-s45")
    b = x.registration.run("t17-lexical-s45")
    assert a.recipe.seed == b.recipe.seed == 45
    assert a.recipe.steps == b.recipe.steps == 8834
    assert a.recipe.pin_hours == b.recipe.pin_hours == [1.0, 434.0]
    assert (
        a.recipe.architecture["teacher_dim"] == 640
        and a.recipe.teacher_sha256
        and not b.recipe.teacher_sha256
    )
    assert a.binding["schedule"] == b.binding["schedule"] == plan.receipt(reg.SCHEDULE)
    assert a.binding["approved"] == b.binding["approved"] == x.registration.approved
    assert a.binding["variant"] != b.binding["variant"]
    assert len(x.lock["owners"]) == 2 and len(x.lock["approved"]) == 2
    assert x.lock["terminal_quality_pending"] and x.lock["terminal_serving_pending"]
    assert x.lock["calibration"]["measured_h100_hours"] < 13
    assert sum(x.lock["historical_teacher_preparation"].values()) == 1.25
    assert x.lock["resource_envelope"]["prior_transfer_hours"] == 13.0
    assert not x.lock["resource_envelope"]["projected_pair"]["measured"]
    paths = gates.layout(tmp_path, a)
    grant, chain = receipts._pack(paths, a, 16384, 120)
    assert not chain
    assert receipts.verify(paths, a, grant, d(grant)) is None
    for bad in (
        dict(grant, until=8834),
        dict(grant, approved=x.prior.approved),
        dict(grant, run_id=b.name),
        dict(grant, run_sha256=d(b.binding)),
        dict(grant, protocol="paired-training-v1"),
        dict(grant, start=2),
    ):
        with pytest.raises(ValueError):
            receipts.verify(paths, a, bad, d(bad))
    assert not list(tmp_path.iterdir())


def test_check_meta_rejects_other_seed_release_clock_or_teacher(test_data):
    x = test_data
    run = x.registration.run("t23-latent-s45")
    from dataclasses import asdict
    from architecture import preset
    from training import config

    m = dict(
        confirmation=run.binding,
        order=run.binding["schedule"]["order"],
        source=run.model["source"],
        release_sha256=run.release,
        seed=45,
        inventory=config.INVENTORY,
        long_dev=config.LONG_DEV,
        screen=run.releases["screen"],
        world=8,
        recipe=run.recipe.fixed(),
        config=asdict(preset(**run.recipe.architecture)),
        annotations=None,
        step=120,
        tokens=120 * 524288,
        pins=[1, 2, 120, 128, 512],
        cost_steps={},
        params=run.model["parameters"],
        teacher_params=199635840,
    )
    run.check_meta(m)
    for field, value in (
        ("teacher_params", 0),
        ("seed", 42),
        ("order", plan.order_id(plan.Schedule("confirmation", 42))),
        ("release_sha256", x.prior.lock["release_sha256"]),
        ("cost_steps", {"1.0": 30}),
        ("world", 16),
        ("tokens", m["tokens"] - 1),
        ("confirmation", dict(run.binding, variant=d("other"))),
    ):
        with pytest.raises(ValueError):
            run.check_meta(dict(m, **{field: value}))


def test_changed_lock_commitments_and_selective_override_rejected(test_data):
    x = test_data
    for changed in (
        replace(x.registration, approved=d("other")),
        replace(x.registration, lock=dict(x.lock, terminal_serving_pending=False)),
    ):
        with pytest.raises(ValueError):
            changed.verify()
    with pytest.raises(ValueError):
        reg.derive(x.prior, x.packet, replace(x.pins, expected=d("other")))
    for role in ("candidate", "control"):
        fake = deepcopy(x.packet)
        fake["intent"][role] = d("changed objective")
        fake["handoff"]["transfer"][role] = fake["intent"][role]
        fake["intent"]["previous"] = d(fake["handoff"])
        updated = replace(
            x.pins, registered=d(fake["intent"]), handoff=d(fake["handoff"]), expected=d(fake)
        )
        with pytest.raises(ValueError):
            reg.derive(x.prior, fake, updated)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda x: x.update(fixture=True),
        lambda x: x.update(rows=[]),
        lambda x: x["matching"].update(positions=1),
        lambda x: x.update(interval="documents only"),
        lambda x: x["serving"]["pairs"].pop(),
        lambda x: x["serving"]["pairs"][1]["cells"][0]["candidate"].update(
            gpu_seconds_per_token=8.0
        ),
        lambda x: x["serving"]["pairs"][1]["cells"][0]["candidate"]["meter"].update(
            committed_tokens=1
        ),
        lambda x: x["constructed_far"]["positions"][
            next(iter(x["constructed_far"]["positions"]))
        ].update(min_gap=262144),
        lambda x: x["constructed_far"]["gpu_hours"][
            next(iter(x["constructed_far"]["gpu_hours"]))
        ]["rates"]["candidate"].update(removed=0.5),
    ],
)
def test_claim_audit_linkage_rejects_self_declared_success(test_data, mutate):
    x = test_data
    doc = deepcopy(x.audit_result)
    mutate(doc)
    binding = confirmation.attestation(x.prior, x.review, x.handoff, doc)
    with pytest.raises(ValueError):
        confirmation.validate(x.prior, x.review, x.handoff, doc, expected=d(binding))


@pytest.mark.parametrize(
    "mutate",
    [
        lambda x: x.update(world=4),
        lambda x: x["arms"]["candidate"]["paths"]["stream"]["execution"].update(
            instrumented_seconds=1000
        ),
        lambda x: x["devices"][4].update(device="V100"),
        lambda x: x["arms"]["candidate"].update(teacher_sha256=None),
        lambda x: x["arms"]["control"]["paths"].pop("stream"),
        lambda x: x["arms"]["control"]["paths"]["stream"]["rows"][4].update(packed=[1, 1024, 60]),
        lambda x: x["arms"]["candidate"]["paths"]["packed"]["rows"][20].update(throughput=1.0),
        lambda x: x["arms"]["candidate"]["paths"]["packed"]["rows"][3].update(
            input_sha256=d("wrong")
        ),
        lambda x: x["arms"]["candidate"]["paths"]["stream"]["rows"][5].update(answer_count=511),
        lambda x: x["arms"]["control"]["paths"]["packed"]["rows"].pop(),
        lambda x: x["arms"]["candidate"]["paths"]["packed"]["profile"].update(measured=99),
        lambda x: x["arms"]["candidate"]["paths"]["stream"]["replay"]["checks"][1].update(
            tolerance_used=1.1
        ),
        lambda x: x["arms"]["control"]["paths"]["packed"]["replay"]["checks"][1].update(
            gradient_values=1
        ),
        lambda x: x["arms"]["candidate"]["paths"]["packed"]["replay"].update(
            checkpoint_sha256=d("other")
        ),
        lambda x: x["arms"]["candidate"]["paths"]["stream"]["execution"]["workers"][0][
            "logical_bytes"
        ].update(teacher=0),
        lambda x: x["arms"]["control"]["paths"]["stream"]["execution"]["workers"][0][
            "mass_audit"
        ].update(nonfinite=1),
        lambda x: [
            p.update(input_sha256=d("other"))
            for role in x["arms"].values()
            for p in role["paths"].values()
        ],
    ],
)
def test_calibration_rejects_rehashed_faults(test_data, mutate):
    x = test_data
    m = deepcopy(x.measurement)
    mutate(m)
    for record in m["arms"].values():
        for value in record["paths"].values():
            value["replay"]["execution_sha256"] = d(value["execution"])
    with pytest.raises(ValueError):
        calibration.assess(
            m, x.arms, expected=d(m), producer=x.pins.producer, release=x.pins.calibration_release
        )


def test_projected_rates_cannot_substitute_for_real_path_or_prior_charges(test_data):
    x = test_data
    base = x.packet["budget"]
    observations = deepcopy(x.lock["calibration"])
    observations["profiles"]["control"]["stream"][
        "observed_global_positions_per_second"
    ] = 40000.0
    with pytest.raises(ValueError, match="stream"):
        reg._financial(base, observations, x.intent)
    for changed in (
        dict(base, charged_transfer_hours=0.0),
        dict(base, charged_transfer_hours=1499.0),
        dict(base, reserve=0.0),
        dict(base, long_rates={k: [10000.0] * 4 for k in dry.ROLES}),
    ):
        with pytest.raises(ValueError):
            reg._financial(changed, x.lock["calibration"], x.intent)


def test_rejects_earlier_or_unmatched_terminal_crossings():
    pair = [
        dict(step=11777, stage=4, positions=c.TOKENS[11777], hours=300.0 + i) for i in range(2)
    ]
    assert receipts._band(pair, [0, 0.5, 1], 0.02) == 1
    for changed in (
        dict(pair[1], hours=330.0),
        dict(pair[1], step=11695, positions=c.TOKENS[11695]),
        dict(pair[1], stage=3, step=11649, positions=c.TOKENS[11649]),
    ):
        with pytest.raises(ValueError):
            receipts._band([pair[0], changed], [0, 0.5, 1], 0.02)


def test_first_cost_crossing_only_allows_one_development_step_of_slippage(tmp_path):
    rows = [
        dict(step=1, hours=0.2, tokens=10),
        dict(step=2, hours=0.4, tokens=20, dev={"loss": 2.0}),
        dict(step=3, hours=0.41, tokens=30),
        dict(step=4, hours=0.45, tokens=40),
    ]

    def write():
        (tmp_path / "training.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    write()
    ok = dict(step=3, hours=0.41, positions=30)
    receipts._first_crossing(tmp_path, ok, 0.39)
    receipts._first_crossing(tmp_path, dict(step=2, hours=0.4, positions=20), 0.39)
    for bad in (
        dict(ok, hours=0.42),
        dict(ok, positions=29),
        dict(step=4, hours=0.45, positions=40),
    ):
        with pytest.raises(ValueError):
            receipts._first_crossing(tmp_path, bad, 0.39)
    del rows[1]["dev"]
    write()
    with pytest.raises(ValueError):
        receipts._first_crossing(tmp_path, ok, 0.39)
    with pytest.raises(ValueError):
        receipts._first_crossing(tmp_path, ok, 0.5)


def test_prior_grant_with_current_run_and_stale_release_fails(test_data, tmp_path):
    run = test_data.registration.run("t23-latent-s45")
    paths = gates.layout(tmp_path, run)
    grant, _ = receipts._pack(paths, run, 16384, 120)
    paths.parent16.mkdir(parents=True)
    path = paths.parent16 / "grant-000001.json"
    path.write_bytes(c.canonical(grant))
    state = dict(step=1, grants={"1": d(grant)})
    assert receipts._validate(paths, run, state) == grant
    old = dict(grant, release_sha256=d("previous release"))
    path.write_bytes(c.canonical(old))
    state["grants"]["1"] = d(old)
    with pytest.raises(ValueError, match="historical transfer release"):
        receipts._validate(paths, run, state)
