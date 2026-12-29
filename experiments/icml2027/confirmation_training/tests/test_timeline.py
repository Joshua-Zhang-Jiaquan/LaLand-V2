"""All five widths simulated on a 3x3 CPU model. No corpus or accelerator labels are measurements."""

from dataclasses import asdict
from types import SimpleNamespace
import pytest
import torch

from data import bundle_path, read, sha
from confirmation import stages
from confirmation.tests.test_stages import report
from confirmation_schedule import plan
from confirmation_schedule.tests.test_schedule import Fake
from finalist_dev import reports
from long_dev131 import contract as pre, verify
from long_dev131.tests import synthetic
from long_training import contract as c
from long_training.tests import test_resume as tiny
from training import config, execution, store, train
from confirmation_training import admission, gates, launcher, receipts, runtime, worker
from confirmation_training.tests.support import packet, registration


class Charge(store.Charge):
    def __init__(self, out):
        super().__init__(out, 8)
        self.tick = 0

    def hours(self):
        self.tick += 1
        return self.previous + 0.0033 * self.tick


def simulation(tmp_path, monkeypatch):
    monkeypatch.setattr(reports, "SCREEN_RELEASE", c.digest(1))
    doc = packet(monkeypatch)
    reg = registration(doc)
    arm = reg.run("c23-latent-s42")
    # The miniature fixture substitutes only model shapes, generated updates and communication.
    arm.model.update(config_sha256=c.digest(asdict(tiny.TinyConfig())), parameters=12)
    paths = gates.layout(tmp_path / "results", arm)
    raw = tmp_path / "fabricated"
    starts = {}
    for i, *_ in plan.PARTS:
        folder = bundle_path(raw, i)
        folder.mkdir(parents=True)
        (folder / "release.json").write_bytes(c.canonical(i))
        assert sha(folder / "release.json") == arm.releases[folder.name]
        starts[folder.name] = i

    synthetic.patch(monkeypatch)
    monkeypatch.setattr(runtime, "student", lambda *args: tiny.Mini())
    monkeypatch.setattr(config, "archive_digest", lambda: arm.release)
    monkeypatch.setattr(config, "releases", lambda root: arm.releases)
    monkeypatch.setattr(worker, "DDP", lambda m, **opts: m)
    monkeypatch.setattr(
        worker, "load_teacher", lambda *args: tiny.Mini().eval().requires_grad_(False)
    )
    monkeypatch.setattr(worker, "Targets", lambda *args: SimpleNamespace(labels=False))
    monkeypatch.setattr(worker, "Bundle", lambda path: Fake(starts[path.name]))
    inputs = []
    stop = set()
    fail = set()
    linked = synthetic.development(16384)["linked"]

    def evaluate(model, root, recipe, width, retrieve):
        if not retrieve:
            return {"causal": 2.0}
        row = report(width, fail="net" if width in fail else None)
        row.pop("promotion")
        row.update(region_metric="shortlist_induced_top4", linked=linked)
        return row

    monkeypatch.setattr(train, "evaluate_dev", evaluate)

    class MiniUpdate:
        def __init__(self, schedule, rank):
            assert rank == 0
            self.schedule = schedule

        def __call__(self, net, opt, bundle, begin, n, b, step, device, recipe, extra, trace):
            assert n == bundle.part.width and b == bundle.part.batch
            assert begin == (step - bundle.part.start) * b
            opt.zero_grad(set_to_none=True)
            with execution.section(trace, "forward"):
                loss = net(torch.ones(2, 3)).square().mean()
            with execution.section(trace, "backward"):
                loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            metrics = tiny.update_metrics(step)
            metrics.update(
                input_sha256=runtime.address(self.schedule, bundle.part, step),
                packed=recipe.policy if step < c.BASE else None,
            )
            inputs.append(step)
            if step in stop:
                (paths.home(config.STEPS[step - 1][0]) / "pause").touch()
            return metrics

    monkeypatch.setattr(runtime, "Update", MiniUpdate)

    def prepare(stage, checkpoint=None, clearance=None, qualification=None):
        until = stage.last if qualification else stage.profile
        return admission.pack(
            paths,
            arm,
            stage.width,
            until,
            checkpoint=checkpoint,
            clearance=clearance,
            qualification=qualification,
        )[0]

    def launch(grant):
        pin = c.digest(grant)
        out = paths.home(gates.Stage(grant["width"]).index)
        out.mkdir(parents=True, exist_ok=True)
        charge = Charge(out)
        w = worker.Worker(arm, paths, grant, pin, raw, None, tiny.CPU, charge)
        status = w.execute()
        store.mark(out, status)
        launcher.exit_record(out, charge, pin, "exit")
        return receipts.inspect(paths, arm, grant, pin)

    return SimpleNamespace(**locals())


def test_ordered_profile_and_terminal_permissions_across_all_widths(tmp_path, monkeypatch):
    z = simulation(tmp_path, monkeypatch)
    s = gates.Stage(16384)
    with pytest.raises(ValueError):
        z.prepare(gates.Stage(65536))
    grant = z.prepare(s)
    z.stop.add(1)
    result = z.launch(grant)
    assert result["status"] == "paused" and result["step"] == 1
    (z.paths.parent16 / "pause").unlink()
    with pytest.raises(ValueError):
        admission.verify(z.paths, z.arm, grant, c.digest(grant))
    pin = result["checkpoint_sha256"]
    prior = None
    for width in stages.CAPS:
        s = gates.Stage(width)
        profile = z.prepare(s, pin, prior)
        assert profile["start"] == (2 if width == 16384 else s.first)
        result = z.launch(profile)
        assert result["status"] == "profile" and result["step"] == s.profile
        pin, approval = result["checkpoint_sha256"], result["receipt_sha256"]
        if not s.index:
            with pytest.raises(ValueError):
                z.prepare(s, pin, prior, "f" * 64)
        continuation = z.prepare(s, pin, prior, approval)
        assert continuation["start"] == s.profile + 1
        result = z.launch(continuation)
        assert (
            result["status"]
            == ("passed", "preflight_required", "passed", "passed", "complete")[s.index]
        )
        pin, prior = result["checkpoint_sha256"], result["receipt_sha256"]
        if s.index == 1:
            ctx = pre.inspect(
                z.paths.parent16,
                z.paths.parent65,
                continuation_sha256=c.digest(continuation["plan"]),
                qualification_sha256=approval,
                checkpoint_sha256=pin,
                dev_sha256=sha(z.paths.parent65 / pre.BOUNDARY),
            )
            z.paths.preflight.mkdir(parents=True)
            data = synthetic.development(131072)
            prior = verify.publish(z.paths.preflight, ctx, data, synthetic.measurement(ctx))
    assert z.inputs == [
        i for i in range(1, 11779) for _ in range(2 if i - 1 in config.STARTS else 1)
    ]
    final = read(z.paths.out / "step-011778.json")
    assert final["tokens"] == 10**10 and len(final["grants"]) == 11
    assert set(final["cost_steps"]) == {"1.0", "100.0"}
    assert final["order"] == plan.order_id(z.arm.schedule)
    assert final["confirmation"]["variant"] == z.arm.binding["variant"]
    stamp = read(z.paths.out / "boundary-524288.json")
    assert stamp["accounting"]["separate_preflight_gpu_hours"] == 0.2
    assert stamp["ordered_review"]["passed"]
    activation = z.paths.parent16 / "grant-000001.json"
    activation.write_bytes(activation.read_bytes() + b" ")
    with pytest.raises(ValueError, match="digest"):
        admission.validate_grants(z.paths, z.arm, final)


def test_reconstruction_rejects_rewritten_prefix_changed_order_and_failed_attempt(
    tmp_path, monkeypatch
):
    z = simulation(tmp_path, monkeypatch)
    s = gates.Stage(16384)
    z.stop.update([1, 3])
    grant = z.prepare(s)
    result = z.launch(grant)
    out = z.paths.parent16
    older = out / "pause"
    older.unlink()
    pin = result["checkpoint_sha256"]
    next_grant = z.prepare(s, pin)
    result = z.launch(next_grant)
    assert result["status"] == "paused" and result["step"] == 3
    older.unlink()
    pin = result["checkpoint_sha256"]
    grant = z.prepare(s, pin)
    with pytest.raises(ValueError):
        admission.verify(z.paths, z.arm, grant, "0" * 64)
    with pytest.raises(ValueError):
        admission.verify(z.paths, z.arm, dict(grant, start=5), c.digest(dict(grant, start=5)))
    for name in ("training.jsonl", "cost.jsonl"):
        path = out / name
        saved = path.read_bytes()
        path.write_bytes(b" " + saved)
        with pytest.raises(ValueError, match="prefix"):
            z.prepare(s, pin)
        path.write_bytes(saved)
    history = out / "training.jsonl"
    saved = history.read_bytes()
    lines = saved.splitlines(keepends=True)
    record = admission._json(lines[-1])
    lines[-1] = c.canonical(dict(record, input_sha256="f" * 64)) + b"\n"
    history.write_bytes(b"".join(lines))
    with pytest.raises(ValueError, match="order"):
        z.prepare(s, pin)
    history.write_bytes(saved)
    launcher.exit_record(out, Charge(out), c.digest(next_grant), "failed")
    with pytest.raises(ValueError, match="exit"):
        z.prepare(s, pin)


def test_negative_development_gate_reports_blocked_and_cannot_promote(tmp_path, monkeypatch):
    z = simulation(tmp_path, monkeypatch)
    s = gates.Stage(16384)
    first = z.launch(z.prepare(s))
    z.fail.add(16384)
    second = z.launch(
        z.prepare(s, first["checkpoint_sha256"], qualification=first["receipt_sha256"])
    )
    assert second["status"] == "blocked" and second["review_required"]
    boundary = read(z.paths.parent16 / "boundary-16384.json")
    assert not boundary["passed"]
    with pytest.raises(ValueError, match="held gate"):
        z.prepare(gates.Stage(65536), second["checkpoint_sha256"], second["receipt_sha256"])
    assert not z.paths.parent65.exists()
