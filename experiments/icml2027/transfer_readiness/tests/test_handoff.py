"""Generated nomination and aggregate snapshots only, without panel rows or timing traces."""

from copy import deepcopy

import pytest

from confirmation import contract, stages
from confirmation_schedule import plan
from confirmation_training.tests import support
from evaluation import decision
from evaluation.long_context import digest
from transfer_readiness import capacity, evidence, protocol


def _matched(intent, seed, basis):
    def values(role):
        fixed = intent["models"][role]
        return dict(
            step=11778,
            positions=10**10,
            world=8,
            precision="bf16",
            checkpoint=digest(["saved", role, seed]),
            variant=intent[role],
            inventory=intent["inventory"],
            order=intent["runs"][str(seed)]["order"],
            cost_trace=digest(["trace", role, seed]),
            seed=seed,
            rounds=fixed["rounds"],
            parameters=fixed["parameters"],
            hours=intent["trainer_hours"],
            executed_flops=1.0,
        )

    return dict(
        seed=seed,
        **decision.training_match(
            values("candidate"),
            values("control"),
            basis,
            intent["bands"],
            intent["hour_tolerance"],
        ),
    )


def _history(model):
    life = [
        dict(
            step=end,
            width=cap,
            positions=decision.exposure(end)["positions"],
            passed=True,
            profile=dict(
                measured=100, throughput=100.0, safe_headroom=True, peak_board_fraction=0.9
            ),
            boundary=dict(span=cap, passed=True),
            check_131072=(dict(span=131072, passed=True) if cap in (65536, 262144) else None),
        )
        for end, cap in zip(stages.EXPECTED_ENDS, stages.CAPS, strict=True)
    ]
    return dict(
        protocol=stages.PROTOCOL,
        complete=True,
        passed=True,
        stopped=False,
        checked=life,
        region_metric=model["region_metric"],
    )


def _report(reg):
    intent = reg.packet["intent"]
    keys = ("42", "43", "44")
    comparisons = {
        basis: dict(
            evidence=dict.fromkeys(
                evidence.FLAGS | ({"predeclared_target"} if basis == "gpu_hours" else set()), True
            ),
            training=[_matched(intent, seed, basis) for seed in protocol.SEEDS],
        )
        for basis in decision.BASES
    }
    gains = dict(
        estimate=0.08, ci95=[0.02, 0.11], by_seed=[0.1, 0.06, 0.08], positive_seeds=3, draws=10000
    )
    comparisons["gpu_hours"].update(
        causal_relative_gain=gains,
        net_exact_gain=deepcopy(gains),
        short_regression={"nll": {domain: dict(estimate=0.005) for domain in decision.DOMAINS}},
        languages={
            lang: dict(
                region=0.8,
                net_exact=0.4,
                far=dict(documents=100, draws=10000, candidate=dict(ci95=[0.2, 0.4])),
            )
            for lang in decision.LANGUAGES
        },
    )
    grid = dict(
        within_serving_budget=True,
        cells=[
            dict(span=n, batch=b, elapsed_ratio=1.15, within_serving_budget=True)
            for n in stages.CAPS
            for b in (1, 8)
        ],
    )
    outcomes = []
    for seed in protocol.SEEDS:
        cost = dict(
            target=100.0,
            within_target=True,
            both_exposed_524k=True,
            max_relative_overshoot=0.0,
            relative_difference=0.0,
        )
        outcomes.append(
            dict(
                seed=seed, cost=cost, **{r: _history(intent["models"][r]) for r in contract.ROLES}
            )
        )
    return dict(
        protocol=digest("independent review identity"),
        registered=reg.registered,
        extension=contract.VERSION,
        stage="confirmation",
        seeds=list(protocol.SEEDS),
        primary="gpu_hours",
        evidence_id=digest("evidence"),
        review_required=True,
        secondary_pending=False,
        secondary_holm={},
        comparisons=comparisons,
        qualification=outcomes,
        serving=dict(pending=False, within_budget=True, grid={k: deepcopy(grid) for k in keys}),
        observations=dict(
            all_boundaries_passed=True,
            within_cost_target=True,
            matched_524k_exposure=True,
            serving_pending=False,
            primary_passed=dict.fromkeys(decision.BASES, True),
        ),
    )


@pytest.fixture(scope="module")
def records():
    with pytest.MonkeyPatch.context() as patch:
        # Substitute only the fabricated inventory and its derived physical-order commitment.
        reg = support.registration(support.packet(patch))
        patch.setattr(protocol, "ORDER", plan.order_id(capacity.SCHEDULE))
        arms = {r: capacity.arm(reg.lock["qualification"][r]["label"]) for r in contract.ROLES}
        report = _report(reg)
        variants = {r: a["transfer_variant"] for r, a in arms.items()}
        prior = dict(
            stage="confirmation",
            approved_for_transfer=True,
            selection=reg.lock["selection"],
            transfer=variants,
            protocol=report["protocol"],
            review_sha256=digest(report),
        )
        future = deepcopy(reg.packet["intent"])
        future.pop("execution")
        future.update(
            stage="transfer",
            scale="1b",
            previous=digest(prior),
            trainer_hours=434.0,
            runs={"45": dict(order=protocol.ORDER, **{k: a["run_id"] for k, a in arms.items()})},
            models={k: a["model"] for k, a in arms.items()},
            serving=dict(
                basis="gpu_hours", efficient=variants["control"], grids={"45": digest("serving")}
            ),
            **variants,
        )
        yield reg, arms, report, prior, future
    plan.order_id.cache_clear()


def test_registration_link_and_unconditional_execution_hold(records):
    reg, arms, review, handoff, future = records
    source = digest([reg.packet, reg.lock, review, handoff, future])
    a = protocol.before(reg)
    b = protocol.after(
        reg,
        review,
        handoff,
        future,
        approved_sha256=digest(handoff),
        transfer_sha256=digest(future),
        speeds={k: (50000,) * 6 for k in contract.ROLES},
    )
    assert a["pair"] == b["pair"] and a["arms"] == b["arms"] == arms
    assert not a["ready_to_train"] and not b["ready_to_train"]
    assert b["cost"]["forecast_within_phase"] and b["cost"]["projected_match"]["matched"]
    assert b["arms"]["candidate"]["teacher"] and b["arms"]["control"]["teacher"] is None
    assert b["cost"]["role"]["candidate"] == b["cost"]["role"]["control"]
    assert any("80 GiB" in reason for reason in b["blockers"])
    assert any("hour pins" in reason for reason in b["blockers"])
    assert source == digest([reg.packet, reg.lock, review, handoff, future])


def test_reject_missing_or_changed_roster(records):
    reg = records[0]
    with pytest.raises(ValueError):
        protocol.before(None)
    renamed = deepcopy(reg)
    renamed.lock["owners"].pop(next(iter(renamed.lock["owners"])))
    with pytest.raises(ValueError, match="unapproved roster"):
        protocol.before(renamed)


@pytest.mark.parametrize(
    "mutation",
    [
        lambda p, f: p.update(approved_for_transfer=False),
        lambda p, f: f.update(shortlist=digest("other")),
        lambda p, f: f.update(selection=digest("other")),
        lambda p, f: f.update(language=digest("sealed")),
        lambda p, f: f["models"]["candidate"].update(parameters=1013403938),
        lambda p, f: f["models"]["control"].update(source=digest("other")),
        lambda p, f: f["runs"]["45"].update(order=digest("wrong physical order")),
        lambda p, f: f["runs"]["45"].update(control="c34-dense-s42"),
        lambda p, f: (
            p["transfer"].update(candidate=digest("other")),
            f.update(candidate=digest("other")),
        ),
    ],
)
def test_remapping_fails_despite_new_digests(records, mutation):
    reg, arms, _, old, doc = records
    p, f = deepcopy(old), deepcopy(doc)
    mutation(p, f)
    f["previous"] = digest(p)
    with pytest.raises(ValueError):
        protocol._intent(reg, arms, p, f, digest(p), digest(f))


@pytest.mark.parametrize(
    "mutation",
    [
        lambda r: r.update(registered=digest("other")),
        lambda r: r.update(protocol=digest("other")),
        lambda r: r.update(seeds=[42, 43]),
        lambda r: r["qualification"].pop(),
        lambda r: r["qualification"][1]["cost"].update(within_target=False),
        lambda r: r["qualification"][1]["control"]["checked"][1]["check_131072"].update(
            passed=False
        ),
        lambda r: r["qualification"][2]["candidate"]["checked"][4]["profile"].update(
            peak_board_fraction=0.98
        ),
        lambda r: r["comparisons"]["positions"]["training"][0]["candidate"].update(
            positions=10**10 - 1
        ),
        lambda r: r["comparisons"]["gpu_hours"]["training"][2]["control"].update(stage=3),
        lambda r: r["comparisons"]["gpu_hours"]["evidence"].update(causal_bound=False),
        lambda r: r["comparisons"]["gpu_hours"]["evidence"].pop("far_recovery"),
        lambda r: r["comparisons"]["gpu_hours"]["training"][0].update(seed=43),
        lambda r: r["comparisons"]["gpu_hours"]["training"][0]["candidate"].update(
            stage_fraction=0.75
        ),
        lambda r: r["comparisons"]["gpu_hours"]["causal_relative_gain"].update(estimate=0.001),
        lambda r: r["comparisons"]["gpu_hours"]["net_exact_gain"].update(ci95=[-0.1, 0.2]),
        lambda r: r["comparisons"]["gpu_hours"]["languages"][decision.LANGUAGES[0]]["far"].update(
            documents=99
        ),
        lambda r: r["serving"]["grid"]["44"]["cells"].pop(),
        lambda r: r["serving"]["grid"]["43"]["cells"][9].update(elapsed_ratio=1.31),
    ],
)
def test_missing_or_failed_aggregate_cannot_be_hidden_by_rehash(records, mutation):
    reg, _, original, handoff, _ = records
    review = deepcopy(original)
    mutation(review)
    with pytest.raises(ValueError):
        evidence.verify(reg, review, dict(handoff, review_sha256=digest(review)))
