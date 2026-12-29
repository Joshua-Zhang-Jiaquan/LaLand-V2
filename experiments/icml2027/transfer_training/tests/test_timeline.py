"""Replay the native worker on two 3x3 CPU stand-ins. No corpus, ranks or real metrics."""

from copy import deepcopy
from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest

from confirmation import stages
from confirmation_schedule import plan
from confirmation_training import gates, worker
from confirmation_training.binding import bind
from confirmation_training.tests import test_timeline as prior
from data import read, sha
from finalist_dev import reports
from long_dev131 import contract as observer, verify
from long_dev131.tests import synthetic
from long_training.tests import test_resume as tiny
from training import store
from transfer_training import calibration, registration as reg, receipts
from .examples import build, d


def _mini_setup(patch):
    patch.setattr(reports, "SCREEN_RELEASE", d(1))
    x = build(patch, target=117.0, tps=180000.0)
    x.registration.verify()
    # The public 1B lock was tested above. Give the generated worker identical
    # recipes and a test-only 12-parameter shape. Every receipt check still runs.
    miniature = deepcopy(x.lock)
    for model in miniature["models"].values():
        model.update(config_sha256=d(asdict(tiny.TinyConfig())), parameters=12)
    sample = replace(x.registration, lock=deepcopy(miniature), approved=d(miniature))

    def tiny_descriptor(p, packet, pins):
        assert p == x.prior and d(packet) == x.pins.expected and pins == x.pins
        return miniature

    patch.setattr(reg, "derive", tiny_descriptor)
    patch.setattr(reg, "teacher_parameters", lambda teacher: 12 if teacher else 0)

    def mini_bytes(arm):
        b = dict(
            parameters=48,
            gradients=48,
            buffers=0,
            optimizer=104,
            teacher=48 if arm["teacher"] else 0,
        )
        return None, b, 12, 38

    patch.setattr(calibration, "_topology", mini_bytes)
    patch.setattr(
        receipts.capacity,
        "arm",
        lambda label: next(a for a in x.arms.values() if a["label"] == label),
    )
    synthetic.patch(patch)
    return sample


def _simulate(home, patch, arm):
    class SyntheticClock(store.Charge):
        def __init__(self, out):
            super().__init__(out, 8)

        def hours(self):
            return max(self.previous, 0.001 + (z.inputs[-1] if z.inputs else 0) * 0.01)

    patch.setattr(prior, "admission", SimpleNamespace(pack=receipts._pack))
    patch.setattr(prior, "receipts", receipts)
    patch.setattr(prior, "Charge", SyntheticClock)
    setup = bind(
        prior.simulation,
        packet=lambda p: None,
        registration=lambda d: SimpleNamespace(run=lambda _: arm),
    )
    z = setup(home, patch)
    patch.setattr(worker, "admission", SimpleNamespace(verify=receipts.verify))
    patch.setattr(tiny, "RECIPE", arm.recipe)
    if not arm.recipe.teacher_sha256:
        patch.setattr(worker, "load_teacher", lambda *a: None)
    z.stop.add(1)
    grant = z.prepare(gates.Stage(16384))
    initial = z.launch(grant)
    assert initial["status"] == "paused" and initial["step"] == 1
    (z.paths.parent16 / "pause").unlink()
    with pytest.raises(ValueError):
        receipts.verify(z.paths, arm, grant, d(grant))
    check = initial["checkpoint_sha256"]
    clearance = None
    profiles, boundaries = {}, {}
    for width in stages.CAPS:
        stage = gates.Stage(width)
        first = z.prepare(stage, check, clearance)
        observation = z.launch(first)
        assert observation["status"] == "profile" and observation["step"] == stage.profile
        assert observation["measured_positions_per_second"] > 0
        profiles[str(width)] = observation["receipt_sha256"]
        check = observation["checkpoint_sha256"]
        remaining = z.prepare(stage, check, clearance, profiles[str(width)])
        result = z.launch(remaining)
        assert (
            result["step"] == stage.last
            and result["status"]
            == ("passed", "preflight_required", "passed", "passed", "complete")[stage.index]
        )
        check, clearance = result["checkpoint_sha256"], result["receipt_sha256"]
        boundaries[str(width)] = clearance
        if width == 65536:
            ctx = observer.inspect(
                z.paths.parent16,
                z.paths.parent65,
                continuation_sha256=d(remaining["plan"]),
                qualification_sha256=profiles[str(width)],
                checkpoint_sha256=check,
                dev_sha256=sha(z.paths.parent65 / observer.BOUNDARY),
            )
            z.paths.preflight.mkdir(parents=True)
            clearance = verify.publish(
                z.paths.preflight, ctx, synthetic.development(131072), synthetic.measurement(ctx)
            )
            preflight = clearance
    z.raw.rename(home / ("fabricated-" + arm.name))
    state = read(z.paths.out / "step-011778.json")
    assert len(state["grants"]) == 11 and state["cost_steps"]["117.0"] == 11700
    return dict(
        step=11778,
        sha256=check,
        release=dict.fromkeys(("parent16", "parent65", "staged"), arm.release),
        crossing_sha256=sha(z.paths.out / "step-011700.pt"),
        grants=state["grants"],
        profiles=profiles,
        boundaries=boundaries,
        preflight_sha256=preflight,
    )


def test_tiny_pair_restarts_all_widths_and_terminal_crossing(tmp_path, monkeypatch):
    try:
        sample = _mini_setup(monkeypatch)
        arms = {}
        for role in ("candidate", "control"):
            run = sample.run(sample.packet["intent"]["runs"]["45"][role])
            with monkeypatch.context() as local:
                arms[role] = _simulate(tmp_path, local, run)
        root = tmp_path / "results"
        proof = dict(seed=45, lock=sample.approved, arms=arms)
        result = receipts.completed(sample, root, proof, expected=d(proof))
        assert result["positions_per_arm"] == 10**10 and result["seed"] == 45
        assert result["crossing"]["within_tolerance"] and result["band"] == 0
        assert result["terminal_quality_pending"] and result["terminal_serving_pending"]
        assert result["accounted_transfer_h100_hours"] == pytest.approx(
            13.0 + 2 * (117.781 + 0.2)
        )
        for mutate in (
            lambda p: p.update(seed=42),
            lambda p: p["arms"]["candidate"].update(
                crossing_sha256=arms["control"]["crossing_sha256"]
            ),
            lambda p: p["arms"]["candidate"].update(preflight_sha256=d("unverified")),
            lambda p: p["arms"]["candidate"]["boundaries"].update({"65536": d("altered")}),
        ):
            changed = deepcopy(proof)
            mutate(changed)
            with pytest.raises(ValueError):
                receipts.completed(sample, root, changed, expected=d(changed))
        name = sample.packet["intent"]["runs"]["45"]["candidate"]
        (root / "parent16" / name / "step-000128.pt").unlink()
        with pytest.raises(ValueError, match="absent protected checkpoint"):
            receipts.completed(sample, root, proof, expected=d(proof))
    finally:
        plan.order_id.cache_clear()
