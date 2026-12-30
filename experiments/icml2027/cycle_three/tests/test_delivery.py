import json
from pathlib import Path
import runpy

import pytest

from data import sha
from ops import controller


recovery = runpy.run_path(
    str(Path(__file__).resolve().parents[4] / "scripts/icml2027-cycle-three-recovery.py")
)


def save(p, value):
    p.write_text(json.dumps(value))


@pytest.fixture
def setup(tmp_path):
    base = tmp_path / "ledger" / "reader"
    a, b = base / "001", base / "002"
    a.mkdir(parents=True)
    (b / "incoming").mkdir(parents=True)
    out = tmp_path / "results" / "reader"
    out.mkdir(parents=True)
    spec = dict(id="reader", phase="screen", config=dict(steps=512))
    resume = dict(step=120)
    save(out / "latest.json", resume)
    (out / "status").write_text("complete")
    (out / "step-000120.pt").write_text("original")
    save(a / "transferred.json", {p.name: sha(p) for p in out.iterdir()})
    save(b / "spec.json", spec)
    save(b / "transfer.json", dict(resume=resume))
    (b / "incoming/exit").write_text("0 100")
    for w, status in [(a, "job_succeeded"), (b, "job_failed")]:
        save(w / "receipt.json", dict(job_id=w.name))
        save(w / "manifest.json", dict(commit="frozen"))
        save(w / "closed.json", dict(job_id=w.name, status=status, running_time_ms=99))
    return b, out, spec


def test_clean_delivery_restart(setup):
    work, out, spec = setup
    assert not controller.restart_boundary(work, out, spec)
    assert recovery["restart_boundary"](work, out, spec)
    with pytest.raises(ValueError):
        recovery["restart_boundary"](work, out, dict(spec, phase="finalist"))
    with pytest.raises(FileNotFoundError):
        recovery["allocation_verified"](work, controller.read(work / "closed.json"))


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("incoming/exit", "1 100"),
        ("closed.json", '{"status":"job_running"}'),
        ("receipt.json", '{"job_id":"wrong"}'),
        ("transferred.json", "{}"),
        ("../001/manifest.json", '{"commit":"changed"}'),
        ("../../../results/reader/step-000120.pt", "partial"),
        ("../../../results/reader/new.pt", "unexpected"),
    ],
)
def test_invalid_boundary(setup, path, value):
    work, out, spec = setup
    (work / path).write_text(value)
    with pytest.raises(ValueError):
        recovery["restart_boundary"](work, out, spec)
