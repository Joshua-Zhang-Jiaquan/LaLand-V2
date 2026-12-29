"""Fabricated scalar records and one-way identifiers. No text, tokens, held cases or GPU."""

from copy import deepcopy

import numpy as np
import pytest

from data import TOKENIZER
from evaluation import decision, long_context as mem
from evaluation.tests.test_decision import training
from evaluation.tests.test_serving import cells
from confirmation import contract as co, secondary, stages
from confirmation.review import review, evidence_id, grid_id
from .test_stages import chain
from .test_selection import bundle
from confirmation import selection


def fabricated_metadata():
    # Independent commitment to the expected grouping. No prompts are constructed.
    audit = mem.digest("synthetic exclusion audit")
    inventory, rows, outcomes = [], [], []
    for lang in mem.LANGUAGES:
        for width in mem.CAPS:

            def key(i):
                return [mem.VERSION, "confirmation", lang, width, mem.digest([lang, width, i])]

            for j, i in enumerate(sorted(range(200), key=lambda k: mem.digest(key(k)))):
                source = key(i)[-1]
                members = [mem.digest([source, "phantom"])]
                inventory.append(dict(domain=lang, span=width, source=source, members=members))
                seed = int(mem.digest(key(i) + ["binding"])[:8], 16)
                row = dict(
                    domain=lang,
                    span=width,
                    source=source,
                    depth=j // 20,
                    families=mem.digest(members),
                    seed=seed,
                    kind="constructed",
                    split="confirmation",
                )
                rows.append(row)
                p, q = mem._placement(width, j // 20, np.random.default_rng(seed))
                values = dict.fromkeys(mem.FIELDS, 0)
                values.update(
                    retained=1, region_hit=1, candidate_hit=1, shortlist_hit=1, hit=1, exact=1
                )
                outcomes.append(
                    dict(
                        **row,
                        **values,
                        gap=width - p - 52,
                        latest_gap=width - q - 52,
                        first_nll=1.0,
                        prompt=mem.digest([source, "mock"]),
                        region_metric="coarse_top4",
                    )
                )
    manifest = dict(
        protocol=mem.VERSION,
        kind="constructed",
        split="confirmation",
        audit=audit,
        tokenizer=TOKENIZER,
        rows=rows,
    )
    return inventory, manifest, outcomes


def fixture(stage="confirmation"):
    inventory, manifest, observed = fabricated_metadata()
    c = [dict(r, exact=0) for r in observed]
    seeds = decision.SEEDS[stage]
    roles = ("candidate", "control")
    records = chain()
    language = [
        dict(
            domain=d,
            source=mem.digest(["language", d, i]),
            family=mem.digest([d, i, "family"]),
            suffix=mem.digest([d, i, "suffix"]),
            span=16384,
            tokens=256,
            bytes=500,
            short=dict(nll=2.0, masked=2.1),
            long=dict(nll=1.97),
        )
        for d in decision.DOMAINS
        for i in range(3)
    ]
    other = [dict(r, long=dict(nll=2.0)) for r in language]
    runs = {
        str(seed): dict(
            candidate=f"a{seed}", control=f"b{seed}", order=training(True, seed)["order"]
        )
        for seed in seeds
    }
    count = 200000000 if stage == "confirmation" else 1000000000
    models = {
        r: dict(
            source=records["source"],
            parameters=count,
            decoder="diffusion",
            rounds=2 if r == "candidate" else 1,
            region_metric="coarse_top4",
        )
        for r in roles
    }
    nominees = bundle()
    shortlist = nominees["shortlist"]
    shortlist["inventory"] = records["inventory"]
    for key, r in nominees["results"].items():
        r["inventory"] = records["inventory"]
    for key, iterative in (("repeated", True), ("faster", False)):
        candidate = training(iterative)["variant"]
        shortlist["screens"][key]["variant"] = candidate
        nominees["results"][key]["variant"] = candidate
    shortlist_sha = mem.digest(shortlist)
    selection_sha = mem.digest(selection.score(nominees, expected_sha256=shortlist_sha))
    prev = (
        None
        if stage == "confirmation"
        else dict(
            stage="confirmation",
            approved_for_transfer=True,
            selection=selection_sha,
            transfer=dict(candidate=training(True)["variant"], control=training(False)["variant"]),
            protocol=mem.digest("earlier"),
            review_sha256=mem.digest("review"),
        )
    )
    endpoints = [
        dict(
            id="en_net",
            metric="net_exact",
            domain="english",
            span=524288,
            far=True,
            alternative="greater",
            basis="gpu_hours",
        ),
        dict(
            id="math",
            metric="causal",
            domain="math",
            span=16384,
            far=False,
            alternative="greater",
            basis="positions",
        ),
    ]
    if stage == "transfer":
        endpoints = []
    lock = dict(
        protocol="paired-v1",
        extension=co.VERSION,
        stage=stage,
        scale=co.SCALES[stage],
        analysis=co.analysis_id(),
        schedule=stages.schedule_id(),
        tokenizer=TOKENIZER,
        inventory=records["inventory"],
        candidate=training(True)["variant"],
        control=training(False)["variant"],
        audit=manifest["audit"],
        selection=selection_sha,
        shortlist=shortlist_sha,
        previous=mem.digest(prev) if prev else None,
        clock="trainer_h100_hours",
        trainer_hours=100.0,
        hour_tolerance=0.02,
        bands=[0.0, 0.5, 1.0],
        runs=runs,
        models=models,
        language=decision.language_inventory(language),
        memory=mem.digest(manifest),
        prompts=co.prompt_id(observed),
        serving=dict(
            basis="positions",
            efficient=training(False)["variant"],
            grids={str(seed): grid_id(cells(training(True, seed)["checkpoint"])) for seed in seeds},
        ),
        secondary=[e["id"] for e in endpoints],
        endpoints=endpoints,
        secondary_method="whole-seed-sign-flip-v1",
        alpha=0.05,
    )
    lock["intent"] = co.intent_id(lock)
    pid = mem.digest(lock)
    histories = {}
    comparisons = []
    timings = {}
    for seed in seeds:
        key = str(seed)
        pair = {"seed": seed}
        packets = {}
        pin = dict(
            requested_trainer_hours=100.0,
            within_tolerance=True,
            max_relative_overshoot=0.0,
            tolerance=0.02,
            checkpoints=[],
        )
        grid = {}
        for role in roles:
            a = role == "candidate"
            t = training(a, seed)
            t.update(
                source=records["source"],
                inventory=records["inventory"],
                run_id=runs[key][role],
                parameters=count,
            )
            pair[role] = dict(
                protocol=pid,
                evaluator=lock["analysis"],
                tokenizer=TOKENIZER,
                training=t,
                split="confirmation",
                checkpoint=t["checkpoint"],
                language=language if a else other,
                memory=observed if a else c,
            )
            packet = dict(
                records,
                seed=seed,
                variant=t["variant"],
                order=t["order"],
                run_id=t["run_id"],
                cost_trace=t["cost_trace"],
            )
            packet["stages"] = [
                dict(r, checkpoint=mem.digest([seed, role, r["step"]])) for r in records["stages"]
            ]
            packet["stages"][-1]["checkpoint"] = t["checkpoint"]
            packets[role] = packet
            pin["checkpoints"].append(
                dict(
                    id=t["run_id"],
                    step=t["step"],
                    stage=4,
                    positions=t["positions"],
                    hours=t["hours"],
                    sha256=t["checkpoint"],
                )
            )
            grid[role] = cells(t["checkpoint"])
        histories[key] = dict(packets, crossing=pin)
        comparisons.append(pair)
        timings[key] = grid
    comparisons = dict(positions=comparisons, gpu_hours=comparisons)
    return dict(
        comparisons=comparisons,
        lock=lock,
        registered=lock["intent"],
        expected=pid,
        inventory=inventory,
        histories=histories,
        timings=timings,
        previous=prev,
        expected_evidence=evidence_id(pid, comparisons, histories, timings),
        nominees=nominees if stage == "confirmation" else None,
    )


@pytest.mark.parametrize("stage", ("confirmation", "transfer"))
def test_end_to_end_paired_review(stage):
    args = fixture(stage)
    out = review(**args)
    assert out["review_required"] and "promotion" not in out
    assert out["observations"]["all_boundaries_passed"]
    assert out["observations"]["matched_524k_exposure"]
    assert out["observations"]["primary_passed"] == {"gpu_hours": True, "positions": True}
    assert out["serving"]["within_budget"] and out["serving"]["prefill_target"]
    if stage == "confirmation":
        assert out["secondary_holm"] == {"en_net": 0.25, "math": 0.25}
        assert out["secondary"]["en_net"]["effect"]["ci95"] == [1.0, 1.0]
        assert not out["secondary"]["en_net"]["reject"]
    else:
        assert out["interval"] == "documents only"
        with pytest.raises(ValueError, match="confirmation decision"):
            review(**dict(args, previous=None))
    lang = out["comparisons"]["positions"]["lengths"]
    assert [x["span"] for x in lang["chinese"]] == list(stages.CAPS)
    assert lang["english"][-1]["far"]["documents"] == 100
    assert lang["english"][-1]["net_exact"]["documents"] == 200


def test_unpinned_environment_crossings_and_aliases():
    args = fixture("transfer")
    lock = args["lock"]
    for k in ("analysis", "tokenizer", "schedule", "audit"):
        changed = dict(lock, **{k: "f" * 64})
        with pytest.raises(ValueError, match="preregistration"):
            co.verify_lock(changed, registered=args["registered"], expected=mem.digest(changed))
    with pytest.raises(ValueError, match="measured evidence"):
        review(**dict(args, expected_evidence="0" * 64))
    match = args["histories"]["45"]["crossing"]
    cost = args["comparisons"]["gpu_hours"][0]
    with pytest.raises(ValueError, match="cost target"):
        co._crossing(dict(match, requested_trainer_hours=98.0), cost, lock)
    match["checkpoints"][1]["step"] -= 1
    with pytest.raises(ValueError, match="selection"):
        co._crossing(match, cost, lock)


def test_reject_changed_offsets_and_invented_retrieval():
    args = fixture("transfer")
    pair = args["comparisons"]["positions"][0]
    lock = args["lock"]
    a = pair["candidate"]
    _, loc, families = co.memory_design(args["inventory"], lock)

    def validate(arm):
        co._arm(arm, lock, 45, "candidate", loc, families)

    with pytest.raises(ValueError, match="run"):
        validate(dict(a, training=dict(a["training"], order="0" * 64)))
    with pytest.raises(ValueError, match="environment"):
        validate(dict(a, evaluator="0" * 64))
    a["memory"][0]["candidate_hit"] = 0
    with pytest.raises(ValueError, match="impossible"):
        validate(a)
    a["memory"][0]["candidate_hit"] = 1
    a["memory"][0]["gap"] += 16
    with pytest.raises(ValueError, match="unregistered"):
        validate(a)
    lock["prompts"] = co.prompt_id(a["memory"])
    a["protocol"] = mem.digest(lock)
    with pytest.raises(ValueError, match="offset"):
        validate(a)
    a["language"][0]["family"] = next(iter(families))
    with pytest.raises(ValueError, match="overlap"):
        validate(a)


def test_sign_permutation_ties_opposite_and_family_checks():
    assert secondary.sign_flip([1.0, 1.0, 1.0], "greater") == 0.125
    assert secondary.sign_flip([1.0, 1.0, 1.0], "two-sided") == 0.25
    assert secondary.sign_flip([0.0, 0.0, 0.0], "less") == 1.0
    assert secondary.sign_flip([-1.0, 0.0, -1.0], "less") == 0.25
    with pytest.raises(ValueError):
        secondary.sign_flip([1.0, np.nan, 1.0], "less")
    lock = fixture()["lock"]
    with pytest.raises(ValueError, match="incomplete"):
        secondary._registered(dict(lock, secondary=lock["secondary"][:1]))
    bad = deepcopy(lock)
    bad["endpoints"][0]["span"] = 262144
    with pytest.raises(ValueError, match="memory"):
        secondary._registered(bad)


def test_permutation_and_bootstrap_against_independent_draws():
    values = np.random.default_rng(56).uniform(0.01, 3.0, size=(3, 7, 2))
    strata = ["en"] * 3 + ["zh"] * 4
    draws = 303
    result = decision.paired(values, strata, relative=True, draws=draws)
    rng = np.random.default_rng(2027)
    seeds = rng.integers(0, 3, (draws, 3))
    en = rng.integers(0, 3, (draws, 3))
    zh = rng.integers(3, 7, (draws, 4))
    samples = []
    for i in range(draws):
        a = values[seeds[i]][:, en[i]].mean((0, 1))
        b = values[seeds[i]][:, zh[i]].mean((0, 1))
        samples.append(1 - (a[0] + b[0]) / (a[1] + b[1]))
    assert result["ci95"] == pytest.approx(np.quantile(samples, [0.025, 0.975]).tolist())
    assert decision.holm(
        {"a": 0.02, "b": 0.01, "c": 0.02, "d": 1.0}, ["d", "a", "c", "b"]
    ) == pytest.approx({"b": 0.04, "a": 0.06, "c": 0.06, "d": 1.0})


def test_nomination_cannot_be_switched_after_review():
    args = fixture()
    args["nominees"]["results"]["plain"]["gpu_hours"]["nll"]["english"] = 1.0
    with pytest.raises(ValueError, match="nomination|nominated"):
        review(**args)


def test_clock_target_exposure_and_pending_serving_grid():
    from confirmation.review import _serving

    args = fixture("transfer")
    launch = args["lock"]
    due = args["histories"]["45"]["crossing"]
    pair = args["comparisons"]["gpu_hours"][0]
    for row in due["checkpoints"]:
        role = "candidate" if row["id"] == "a45" else "control"
        earlier = decision.exposure(10881)
        row.update(step=10881, stage=1, positions=earlier["positions"])
        pair[role]["training"].update(step=row["step"], positions=row["positions"])
    response = co._crossing(due, pair, launch)
    assert not response["both_exposed_524k"] and response["within_target"]
    assert _serving(launch, args["comparisons"], None)["pending"]


def test_reader_rejects_embedded_approvals_or_duplicate_keys():
    from confirmation.__main__ import decode

    for raw in (b'{"lock":{},"lock":{}}', b'{"registered":"proposed"}', b'{"timings":NaN}'):
        with pytest.raises(ValueError):
            decode(raw)


def test_serving_workload_cannot_change_together():
    from confirmation.review import _serving

    args = fixture("transfer")
    for key in co.ROLES:
        args["timings"]["45"][key][0]["workload"] = mem.digest("changed both")
    with pytest.raises(ValueError, match="workload"):
        _serving(args["lock"], args["comparisons"], args["timings"])


def test_pre_case_intent_and_invalid_settings():
    args = fixture()
    public = {k: v for k, v in args["lock"].items() if k not in co.PRIVATE_PINS}
    assert co.verify_intent(public, registered=args["registered"]) == (42, 43, 44)
    for fields in (
        dict(bands=[0, 0.5, 0.5, 1]),
        dict(serving=dict(public["serving"], grids={})),
        dict(secondary=[]),
        dict(models=dict(public["models"], control=dict(public["models"]["control"], rounds=2))),
    ):
        changed = dict(public, **fields)
        with pytest.raises(ValueError):
            co.verify_intent(changed, registered=co.intent_id(changed))
