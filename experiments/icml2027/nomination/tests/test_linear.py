"""The S16 adapter reads generated records and leaves the frozen validators intact."""

import ast
from copy import deepcopy
from dataclasses import asdict
import hashlib
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from analysis_dev import screens
from architecture import preset
from campaign import matrix
from confirmation_training.binding import bind
from data import bundle_path, bundles
from evaluation.long_context import digest
from finalist_dev import reports
from finalist_dev.tests import fakes
from nomination import linear
from ops import controller, report as frozen
from training import config, execution, qualification

NAME = "s16-linear-s42"


def _spec(step=512):
    label = "16-linear"
    screen = matrix.experiment(label, matrix.catalog()[label], screens.SUBJECT)
    return screen if step == 512 else matrix.extend(screen)


def _identity(spec):
    recipe = config.Recipe(**spec["config"])
    return dict(recipe=recipe.fixed(), config=asdict(preset(**recipe.architecture)))


def test_only_registered_differences_from_frozen_code():
    for original, adapted, guard in (
        (frozen.research, linear._research, 'cfg.architecture["retrieval"] != "none"'),
        (
            reports._qualification,
            linear._qualification,
            'recipe["architecture"]["retrieval"] != "none"',
        ),
    ):
        expected = ast.parse(inspect.getsource(original)).body[0]
        actual = ast.parse(inspect.getsource(adapted)).body[0]
        expected.name = adapted.__name__
        # Permit exactly the additional worker validation and the retrieval condition.
        if original is frozen.research:
            (loop,) = [node for node in expected.body if isinstance(node, ast.For)]
            body = loop.body
        else:
            body = expected.body
        (gate,) = [n for n in body if isinstance(n, ast.If) and isinstance(n.test, ast.BoolOp)]
        gate.test.values.insert(0, ast.parse(guard, mode="eval").body)
        if original is frozen.research:
            extra = ast.parse("_workers(spec, identity, side, execution)").body[0]
            body.insert(body.index(gate), extra)
        assert ast.dump(actual) == ast.dump(expected)


@pytest.mark.parametrize(
    "other",
    ["s15-recent-s42", "s17-lexical-s42", "s16-linear-s43", "s36-linear-s42", "s38-hybrid-s42"],
)
def test_non_s16_delegation(other):
    # Bind only the test's private function copies. No global patch.
    probes = SimpleNamespace(
        research=lambda root, name: (root, name),
        snapshot=lambda *a, **kw: (a, kw),
    )
    research = bind(linear.research, frozen=probes)
    snapshot = bind(linear.snapshot, reports=probes)
    assert research("root", other) == ("root", other)
    args = (dict(recipe=dict(id=other)), {"id": other}, {})
    opts = dict(expected_report=digest(other), teacher={"test": True})
    assert snapshot(*args, **opts) == (args, opts)


def _snapshot_fixture(step=512):
    # Private copies use the digest of this invented bundle inventory.
    files = {bundle_path(Path("."), i).name: digest(i) for i, *_ in bundles()}
    files["screen"] = reports.SCREEN_RELEASE
    inventory = hashlib.sha256("".join(files.values()).encode()).hexdigest()
    order = bind(reports.order_id, INVENTORY=inventory)
    cursor = bind(reports.cursor, order_id=order, INVENTORY=inventory)
    native = bind(reports.snapshot, cursor=cursor)
    adapter = bind(linear.snapshot, reports=SimpleNamespace(snapshot=native))
    meta = fakes.receipts(NAME, step, files)
    meta.update(**_identity(_spec(step)), inventory=inventory)
    report = fakes.aggregate(meta)
    del report["profiles"][0]["cost"]["mass_audit"]
    return adapter, native, report, meta, files


@pytest.mark.parametrize("step", [512, 2048])
def test_snapshot_changes_only_audit_applicability(step):
    adapter, native, report, meta, files = _snapshot_fixture(step)
    pin = digest(report)
    with pytest.raises(ValueError, match="missing subtraction audit"):
        native(report, meta, files, expected_report=pin)
    result = adapter(report, meta, files, expected_report=pin)
    assert result["qualified"] and result["step"] == step
    assert result["aggregate"] == pin == digest(report)
    assert "mass_audit" not in report["profiles"][0]["cost"]
    assert reports.snapshot.__globals__["_qualification"] is reports._qualification
    with pytest.raises(ValueError, match="changed operations report"):
        adapter(report, meta, files, expected_report=digest("other"))
    with pytest.raises(ValueError, match="unexpected teacher"):
        adapter(report, meta, files, expected_report=pin, teacher={})
    report["profiles"][0]["profile"]["peak_board_fraction"] = 0.968
    assert not adapter(report, meta, files, expected_report=digest(report))["qualified"]
    report["profiles"][0]["profile"]["measured"] -= 1
    with pytest.raises(ValueError, match="unverified screen qualification"):
        adapter(report, meta, files, expected_report=digest(report))


def test_reject_fabricated_telemetry_and_changed_config():
    adapter, _, report, meta, files = _snapshot_fixture()
    for value in (None, {}, {"coordinates": 1, "nonfinite": 0, "flagged": 0}):
        changed = deepcopy(report)
        changed["profiles"][0]["cost"]["mass_audit"] = value
        with pytest.raises(ValueError, match="unexpected S16 subtraction audit"):
            adapter(changed, meta, files, expected_report=digest(changed))
    for changes in (
        dict(retrieval="recent"),
        dict(copy_dim=False),
        dict(adjusted=1),
        dict(rounds=1),
    ):
        changed, side = deepcopy((report, meta))
        changed["recipe"]["architecture"].update(changes)
        side["config"].update(changes)
        with pytest.raises(ValueError, match="registered S16"):
            adapter(changed, side, files, expected_report=digest(changed))
    side = deepcopy(meta)
    side["config"]["encoder_layers"] += 1
    with pytest.raises(ValueError, match="registered S16"):
        adapter(report, side, files, expected_report=digest(report))
    changed = deepcopy(report)
    changed["recipe"]["id"] = "s17-lexical-s42"
    changed["recipe"]["architecture"]["retrieval"] = "lexical"
    with pytest.raises(ValueError, match="missing subtraction audit"):
        reports._qualification(changed["profiles"][0], changed["recipe"])


def _worker_inputs(tmp_path):
    """Synthetic ledger, trainer log and execution sample. No model or real inputs."""
    write = controller.save
    spec = _spec()
    run = tmp_path / "results" / NAME
    attempt = tmp_path / "ledger" / NAME / "001"
    manifest = tmp_path / "release" / "example" / "files.sha256"
    for p in (run, attempt, manifest.parent):
        p.mkdir(parents=True)
    manifest.write_text("synthetic release")
    release = controller.digest(manifest)
    write(attempt / "spec.json", spec)
    write(
        attempt / "manifest.json",
        dict(
            commit="example",
            release=release,
            name=NAME + "/001",
            spec=controller.digest(attempt / "spec.json"),
        ),
    )
    write(
        attempt / "closed.json", dict(job_id="test", status="job_succeeded", running_time_ms=600000)
    )
    write(attempt / "receipt.json", dict(job_id="test"))
    write(attempt / "request.json", {})
    (attempt / "exit").write_text("0 600")
    (attempt / "gpu.csv").write_text(
        "".join(
            f"1970/01/01 00:00:{s:02d}.000, {i}, 80, 40000, 80000, 400\n"
            for s in range(21, 51)
            for i in range(8)
        )
    )
    rows, events = fakes.logs(stop=512, pauses=())
    for row in rows:
        row.update(
            seconds=1.0,
            throughput=524288.0,
            grad=1.0,
            denoise=1.0,
            objective=1.0,
            answers=1.0,
            router=0.0,
            background=0.5,
            lr=0.0002,
            state_loss=0.0,
            board_gib=40.0,
            reserved_gib=35.0,
            peak_board_fraction=0.5,
            mean_board_fraction=0.4,
            mean_gpu_busy=0.8,
        )
    for e in events:
        e["epoch"] = e["step"]
    for name, lines in (("training", rows), ("cost", events)):
        (run / (name + ".jsonl")).write_text("".join(json.dumps(x) + "\n" for x in lines))
    prof = qualification.summarize(rows[:120], 0)
    sample = dict(
        version=execution.VERSION,
        width=16384,
        world=8,
        step=2,
        positions=524288,
        total=dict(matrix_flops=123456),
        workers=[dict(rank=i) for i in range(8)],
    )
    measured = run / "execution-16384.json"
    write(measured, sample)
    replay = dict(
        step=2,
        checks=[dict(values=31, max_abs=0.0) for _ in range(8)],
        execution_sha256=controller.digest(measured),
    )
    write(run / "profile-16384.json", prof)
    write(run / "replay-16384.json", replay)
    write(run / "cost-profile-16384.json", execution.rates(sample, prof))
    cfg = dict(**_identity(spec), seed=42, world=8, source=digest("source"), release_sha256=release)
    write(run / "run.json", dict(**cfg, params=200000000, trainable=198000000, teacher_params=0))
    ckpt = run / "step-000512.pt"
    ckpt.write_bytes(b"synthetic payload")
    pin = controller.digest(ckpt)
    write(
        ckpt.with_suffix(".json"),
        dict(**cfg, step=512, tokens=268435456, sha256=pin, replays={"0": replay}),
    )
    write(run / "latest.json", dict(step=512, sha256=pin))
    (run / "status").write_text("complete")
    return run, spec, sample


def test_operations_report_on_unsubtracted_execution(tmp_path):
    run, spec, sample = _worker_inputs(tmp_path)
    with pytest.raises(ValueError, match="no subtraction measurement"):
        frozen.research(tmp_path, NAME)
    out = linear.research(tmp_path, NAME)
    assert out["profiles"][0]["cost"] == controller.read(run / "cost-profile-16384.json")
    assert "mass_audit" not in out["profiles"][0]["cost"]
    for bad in (
        sample["workers"][:-1],
        sample["workers"][::-1],
        [dict(w, mass_audit=None) for w in sample["workers"]],
    ):
        with pytest.raises(ValueError, match="eight S16 workers"):
            linear._workers(spec, _identity(spec), _identity(spec), dict(sample, workers=bad))
    with pytest.raises(ValueError, match="S16 screen"):
        linear._workers(
            dict(spec, config=dict(spec["config"], seed=43)),
            _identity(spec),
            _identity(spec),
            sample,
        )
    (run / "execution-16384.json").write_text("{}")
    with pytest.raises(ValueError, match="replay record mismatch"):
        linear.research(tmp_path, NAME)
