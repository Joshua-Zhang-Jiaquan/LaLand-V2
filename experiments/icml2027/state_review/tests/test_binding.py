"""Exercise actual controller request assembly against generated stores and local receipts."""

import pytest

from confirmation_training.binding import bind
from state_loop import recipe
from state_mount.tests.test_mount import example
import state_review as r
from state_review.hooks import Hooks


@pytest.mark.parametrize("arm", recipe.ROSTER)
def test_registered_curriculum_accepts_full_stops(example, arm):
    x = example
    hooks = Hooks(x.private, x.pilot, {})
    for step in r.STOPS:
        spec = recipe.spec_for(recipe.design(arm, step), 90)
        assert hooks.validate_spec(spec) == spec["id"]
        assert hooks.train_module(spec) == "state_loop.train"
    with pytest.raises(ValueError):
        hooks.validate_spec(dict(spec, phase="screen"))


@pytest.mark.parametrize("arm", recipe.ROSTER)
def test_original_request_builder_never_calls_real_scheduler(example, monkeypatch, arm):
    x = example
    origin = x.private / "ledger" / x.teacher.parent.name / "001/spec.json"
    r.ops.save(origin, dict(id=x.teacher.parent.name, phase="screen"))
    project = "generated"
    billing = r.hashlib.sha256(project.encode()).hexdigest()
    monkeypatch.setattr(r.ledger, "PROJECT", billing)
    monkeypatch.setattr(r, "TEACHER_DIGEST", x.review["teacher"])
    ctx = dict(
        commit=x.review["commit"],
        release=x.review["release"],
        source=x.review["source"],
        teacher=x.review["teacher"],
        teacher_sidecar=x.review["teacher_sidecar"],
        prior=r.digest("completed"),
        billing=billing,
    )
    proposal = r.plan(arm, 120, 90, ctx)
    hooks = Hooks(x.private, x.pilot, proposal)
    spec = recipe.spec_for(recipe.design(arm, 120), 90)
    rid = spec["id"]
    r.ops.save(
        x.private / "locks" / recipe.VERSION / (proposal["review"] + ".json"),
        proposal["ticket"],
        True,
    )
    seen = []

    def query(action, argument):
        if action == "CreateJob":
            assert not seen
            data = r.mount.read(argument)
            seen.append(data)
            return dict(data, job_id="generated")
        assert action == "GetJob" and argument == dict(job_id="generated")
        return dict(
            seen[0],
            job_id="generated",
            gpu_count=8,
            priority_name="4",
            status="job_running",
        )

    def write(path, value, *unused):
        if path.name == "manifest.json":
            value = hooks.stamp(path, value)
        r.ops.save(path, value, True)

    def snapshot(private, template, pilot):
        return dict(
            committed=24,
            charged_and_reserved=dict.fromkeys(r.ops.PHASE_HOURS, 0),
            states={},
        )

    monkeypatch.setattr(r.ops, "q", lambda *args: pytest.fail("live scheduler"))
    monkeypatch.setattr(r.ops, "git", lambda *args: pytest.fail("remote dependency"))

    def frozen(store, commit):
        assert store == x.private and commit == ctx["commit"]
        return x.release

    # Replace only the external network and ledger inputs. Controller capacity,
    # worker arguments, staging, verification and history replay are real.
    execute = bind(
        r.ops.submit,
        validate_spec=hooks.validate_spec,
        train_module=hooks.train_module,
        phase_inventory=hooks.inventory,
        shlex=hooks,
        save=write,
        q=query,
        freeze=frozen,
        account=snapshot,
    )
    template = dict(
        workspace_id="w",
        logic_compute_group_id="g",
        project_id=project,
        task_priority=4,
        framework_config=[
            dict(
                instance_count=1,
                instance_spec_price_info=dict(gpu_info=dict(gpu_type="H100")),
            )
        ],
    )
    result = execute(x.private, x.pilot, template, spec, ctx["commit"], False)
    assert result["run"] == rid and len(seen) == 1
    remote = x.root / "ledger" / rid / "001"
    assert seen[0]["command"] == r.reviewed_command(
        x.root, remote, x.pilot, ctx["commit"], r.sha(remote / "manifest.json")
    )
    (remote / "exit").write_text("0 123")
    r.ops.save(
        x.private / "ledger" / rid / "001/closed.json",
        dict(job_id="generated", status="job_succeeded", running_time_ms=450000),
    )
    proof = r.history(x.private, x.root, rid, ctx, pilot=x.pilot)
    assert proof["attempts"] == 1 and proof["through"] == 120
    assert proof["paid"] == 1.0 and not proof["past"]
    with pytest.raises(ValueError):
        hooks.approved(recipe.spec_for(recipe.design(arm, 120), 91))
