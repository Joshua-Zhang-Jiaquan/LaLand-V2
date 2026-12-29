"""Fabricated public commitments, reviewer outputs and operator measurements for fault injection."""

from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
from types import SimpleNamespace

from analysis_dev import screens
from campaign import matrix
from claim_audit import cost, distance, protocol as audit
from confirmation import selection
from confirmation_schedule import plan
from confirmation_training import runtime
from confirmation_training.tests import support
from evaluation import decision
from long_training import contract as c, evidence as ev
from phase_d_parent import roster
from training import execution, qualification
from transfer_readiness import capacity, protocol as dry
from transfer_readiness.tests.test_handoff import _report
from transfer_training import calibration, confirmation, registration as reg

d = c.digest


def _prior(monkeypatch):
    doc = support.packet(monkeypatch)
    old = doc["intent"]
    # Change the invented single-pass winner to a native serving-compatible arm.
    nominee = doc["nominees"]
    label = "17-lexical"
    for basis in decision.BASES:
        nominee["results"]["s17-lexical-s42"][basis]["nll"] = dict.fromkeys(
            decision.DOMAINS, 2.05
        )
    choice = selection.score(nominee, expected_sha256=old["shortlist"])
    old.update(selection=d(choice), **choice["selected"])
    old["models"]["control"] = roster.model_spec(
        matrix.experiment(label, matrix.catalog(capacity.ANCHOR)[label], screens.SUBJECT)
    )[0]
    for key, row in old["runs"].items():
        row["control"] = f"c{label}-s{key}"
    old["serving"]["efficient"] = old["control"]
    monkeypatch.setattr(dry, "ORDER", plan.order_id(capacity.SCHEDULE))
    return support.registration(doc)


def _claims(prior):
    out = _report(prior)
    out.update(
        interval="seed and stratified documents", bootstrap_seed=decision.SEED, secondary={}
    )
    measured = dict(
        version=audit.VERSION,
        stage="confirmation",
        fixture=False,
        review_required=True,
        pairs=3,
        interval=out["interval"],
        matching=dict(
            positions=True,
            gpu_hours=True,
            all_boundaries_passed=True,
            within_cost_target=True,
            matched_524k_exposure=True,
        ),
        serving_basis="gpu_hours",
        serving=dict(within_budget=True, prefill_target=True, pairs=[]),
        constructed_far={},
    )
    short = out["comparisons"]["gpu_hours"]["short_regression"]
    short["masked"] = deepcopy(short["nll"])
    for basis in decision.BASES:
        langs = out["comparisons"][basis]["languages"] = {}
        measured["constructed_far"][basis] = {}
        for lang in decision.LANGUAGES:
            far = dict(
                documents=100,
                draws=10000,
                candidate=dict(estimate=0.35, ci95=[0.2, 0.45]),
                control=dict(estimate=0.25, ci95=[0.15, 0.35]),
            )
            langs[lang] = dict(region=0.85, net_exact=0.30, far=far)
            measured["constructed_far"][basis][lang] = dict(
                min_gap=270000,
                max_gap=518000,
                net_exact=deepcopy(far),
                rates={
                    k: dict(dict.fromkeys(distance.FIELDS, 0.0), exact=far[k]["estimate"])
                    for k in dry.ROLES
                },
            )
    out["serving"]["prefill_target"] = True
    for grid in out["serving"]["grid"].values():
        grid.update(
            complete_meter=True, power_available=False, prefill_exponents={"1": {}, "8": {}}
        )
        pair = dict(prefill_exponents=grid["prefill_exponents"], power_complete=False, cells=[])
        for cell in grid["cells"]:
            total = cell["span"] * cell["batch"]
            meter = dict(
                dict.fromkeys(cost.BASE | cost.READS, 0),
                committed_tokens=total,
                state_device_bytes=8192,
                archive_device_bytes=4096,
                inserted_pages=total // 16,
                index_queries=1,
            )
            record = dict(
                **{k: dict(p50=1.0) for k in cost.CLOCKS},
                repeats=2,
                warmups=1,
                peak_allocated_bytes=16384,
                peak_reserved_bytes=65536,
                meter=meter,
            )
            pair["cells"].append(
                dict(
                    **cell,
                    candidate=dict(**record, gpu_seconds_per_token=1.15),
                    efficient=dict(**record, gpu_seconds_per_token=1.0),
                )
            )
        measured["serving"]["pairs"].append(pair)
    return out, measured


def _path(arm, mode, tps):
    recipe, logical, gs, values = calibration._topology(arm)
    dt = calibration.SIZE / tps
    rows = [
        dict(
            step=i,
            width=16384,
            batch=32,
            stage=0,
            packed=recipe.policy if mode == "packed" else None,
            seconds=dt,
            throughput=tps,
            hours=(i + (1 if i == 1 else 2)) * dt * 8 / 3600,
            allocated_gib=62.0,
            reserved_gib=65.0,
            board_gib=68.0,
            mean_board_fraction=0.8,
            peak_board_fraction=0.85,
            mean_gpu_busy=0.99,
            **dict.fromkeys(ev.ERRORS | {"background"}, 1.0),
            answer_count=512,
            lr=recipe.lr(i, calibration.SIZE * i),
            input_sha256=address,
        )
        for i, address in enumerate(runtime.history(capacity.SCHEDULE, 120), 1)
    ]
    op = {
        k: {"mm": dict(matrix_flops=10**14, calls=1)} for k in ("forward", "backward", "targets")
    }
    op["optimizer"] = {"AdamW.decay": dict(nonlinear_calls=arm["memory"]["trainable"], calls=1)}
    part = dict(
        ops=op,
        logical_bytes=logical,
        instrumented_phase_seconds=dict.fromkeys(op, 0.1),
        allocated_peak_bytes=62 * capacity.GIB,
        reserved_peak_bytes=65 * capacity.GIB,
        mass_audit=dict(flagged=0, nonfinite=0, nonpositive=0, coordinates=1000, eps_multiple=16),
    )
    work = execution.combine([deepcopy(part) for _ in range(8)], 2, rows[1], rows[1])
    stat = dict(
        values=values,
        gradient_values=gs,
        tolerance_used=0.3,
        peak_board_fraction=0.85,
        max_abs=1e-6,
        gradient_max_abs=1e-7,
        loss_differences=dict.fromkeys(ev.ERRORS, 0.0),
    )
    checkpoint = d([arm["run_id"], mode, "scratch"])
    return dict(
        input_sha256=calibration.INPUT,
        checkpoint_sha256=checkpoint,
        rows=rows,
        profile=qualification.summarize(rows, 0),
        execution=work,
        replay=dict(
            step=2,
            execution_sha256=d(work),
            checks=[deepcopy(stat) for _ in range(8)],
            input_sha256=rows[1]["input_sha256"],
            checkpoint_sha256=checkpoint,
        ),
    )


def build(monkeypatch, *, target=434.0, tps=50000.0):
    prior = _prior(monkeypatch)
    review, audit_result = _claims(prior)
    arms = {k: capacity.arm(prior.lock["qualification"][k]["label"]) for k in dry.ROLES}
    variants = {k: v["transfer_variant"] for k, v in arms.items()}
    handoff = dict(
        stage="confirmation",
        approved_for_transfer=True,
        selection=prior.lock["selection"],
        transfer=variants,
        protocol=review["protocol"],
        review_sha256=d(review),
    )
    intent = deepcopy(prior.packet["intent"])
    intent.pop("execution")
    intent.update(
        stage="transfer",
        scale="1b",
        previous=d(handoff),
        trainer_hours=target,
        runs={"45": dict(order=dry.ORDER, **{k: a["run_id"] for k, a in arms.items()})},
        models={k: a["model"] for k, a in arms.items()},
        serving=dict(basis="gpu_hours", efficient=variants["control"], grids={"45": d("test")}),
        **variants,
    )
    source = prior.packet["operations"]["manifest"] + "".join(
        f"{pin}  {name}\n" for name, pin in sorted(reg.files().items())
    )
    measurement = dict(
        protocol=calibration.VERSION,
        release_sha256=d("calibration release"),
        runtime_sha256=dry.RUNTIME,
        producer_sha256=d("producer"),
        world=8,
        precision="bf16",
        backend="nccl",
        devices=[
            dict(
                rank=i, device="synthetic H100", capability=[9, 0], total_bytes=80 * capacity.GIB
            )
            for i in range(8)
        ],
        arms={
            k: dict(
                run_id=a["run_id"],
                variant=a["transfer_variant"],
                config_sha256=a["config_sha256"],
                teacher_sha256=a["teacher"],
                paths={p: _path(a, p, tps) for p in calibration.PATHS},
            )
            for k, a in arms.items()
        },
    )
    packet = dict(
        protocol=reg.VERSION,
        intent=intent,
        handoff=handoff,
        review=review,
        audit=audit_result,
        calibration=measurement,
        release=dict(
            commit=d("fake-commit"),
            manifest=source,
            release_sha256=sha256(source.encode()).hexdigest(),
        ),
        budget=dict(
            reserve=0.2, long_rates={k: [tps] * 4 for k in arms}, charged_transfer_hours=13.0
        ),
    )
    pins = reg.Pins(
        registered=d(intent),
        expected=d(packet),
        handoff=d(handoff),
        confirmation=d(confirmation.attestation(prior, review, handoff, audit_result)),
        calibration=d(measurement),
        producer=measurement["producer_sha256"],
        calibration_release=measurement["release_sha256"],
    )
    lock = reg.derive(prior, packet, pins)
    registration = reg.Registration(prior, packet, pins, lock, d(lock))
    return SimpleNamespace(**locals())
