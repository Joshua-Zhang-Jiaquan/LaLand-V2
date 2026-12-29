from copy import deepcopy
from hashlib import sha256
import pytest

from phase_d_parent import roster
from phase_d_parent.tests import fakes
from confirmation_training import registration as reg
from confirmation_training.tests.support import packet, registration


def test_sole_physical_order_lock_and_native_roster_checks(monkeypatch):
    doc = packet(monkeypatch)
    registration0 = registration(doc).verify()
    lock = registration0.lock
    assert len(lock["approved"]) == 6
    assert sum(lock["teacher_preparation"].values()) == 1.25
    records = []
    for seed in roster.SEEDS:
        a, b = (registration0.run(f"c{label}-s{seed}") for label in ("23-latent", "34-dense"))
        assert a.schedule == b.schedule
        assert a.binding["pair"] == b.binding["pair"]
        assert a.binding["schedule"] == b.binding["schedule"]
        assert a.binding["schedule"]["order"] == reg.order(seed) != roster.order_id(seed)
        assert a.recipe.teacher_sha256 and not b.recipe.teacher_sha256
        assert a.recipe.pin_hours == b.recipe.pin_hours == [1.0, 100.0]
        records.append(a.binding["schedule"]["order"])
    assert len(set(records)) == 3
    assert roster.order_id(42) != reg.order(42)
    assert roster.VERSION == "phase-d-parents-v1"
    with pytest.raises(ValueError):
        roster.proposed(doc, **fakes.pins(doc))
    for mutate in (
        lambda p: p["intent"]["runs"]["42"].update(order=roster.order_id(42)),
        lambda p: p["intent"]["execution"]["schedules"]["42"]["generators"].update(corruption=42),
        lambda p: p["intent"]["execution"].update(runtime="e" * 64),
        lambda p: p["intent"].update(language="f" * 64),
        lambda p: p["intent"]["runs"]["43"].update(candidate="c23-latent-s42"),
        lambda p: p["operations"].update(later_gpu_hours=2300),
    ):
        altered = deepcopy(doc)
        mutate(altered)
        with pytest.raises(ValueError):
            registration(altered)
    lock["execution"]["runtime"] = "1" * 64
    with pytest.raises(ValueError):
        registration0.verify()


def test_wrong_runtime_manifest_is_rejected_even_with_rehashed_intent(monkeypatch):
    doc = packet(monkeypatch)
    ops = doc["operations"]
    ops["manifest"] = ops["manifest"].replace(
        "confirmation_training/runtime.py", "other/runtime.py"
    )
    ops["release_sha256"] = sha256(ops["manifest"].encode()).hexdigest()
    doc["intent"]["execution"]["release_sha256"] = ops["release_sha256"]
    with pytest.raises(ValueError, match="runtime release"):
        registration(doc)


def test_public_cli_binds_one_run_and_rejects_unapproved_restarts(monkeypatch, tmp_path):
    from confirmation_training import __main__ as cli
    from long_training import contract as c

    doc = packet(monkeypatch)

    def op(*args):
        return cli.command(cli.parser().parse_args([str(a) for a in args]))

    assert (
        op("describe", "--release-sha256", doc["operations"]["release_sha256"])
        == doc["intent"]["execution"]
    )
    path = tmp_path / "packet.json"
    path.write_bytes(c.canonical(doc))
    lock = tmp_path / "proposal.json"
    config = [
        "--packet",
        path,
        "--expected",
        c.digest(doc),
        "--registered",
        fakes.pins(doc)["registered"],
    ]
    approved = op("propose", *config, "--out", lock)["lock_sha256"]
    config += ["--lock", lock, "--approved", approved]
    assert op("verify", *config)["verified"]
    results = tmp_path / "results"
    path = tmp_path / "grant.json"
    common = [*config, "--results", results, "--run-id", "c34-dense-s44"]
    command = ["prepare", *common, "--out", path]
    pin = op(*command, "--width", 16384, "--until", 120)["grant_sha256"]
    permit = c.checked_plan(path, pin)
    assert permit["start"] == 1 and permit["run_id"] == "c34-dense-s44"
    assert permit["approved"] == approved and not results.exists()
    with pytest.raises(ValueError):
        op(*command, "--width", 16384, "--until", 8834)
    with pytest.raises(ValueError):
        op(*command, "--width", 65536, "--until", 8954)
    with pytest.raises(ValueError):
        op("inspect", *common, "--grant", path, "--grant-sha256", "0" * 64)
    assert not results.exists()
