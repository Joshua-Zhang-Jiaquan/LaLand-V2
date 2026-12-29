"""Profile and matched-cost decisions are independent of validation scores."""

import pytest
from data import read, save, sha

from training import audit, store
from training.config import INVENTORY, LONG_DEV, Recipe
from training.qualification import profile


def write_run(out, rate=100.0, hours=1.01, seed=42, policy=None):
    out.mkdir(exist_ok=True)
    recipe = Recipe(id=out.name, seed=seed, steps=128, policy=policy, pin_hours=[1.0])
    info = dict(
        config={},
        recipe=recipe.fixed(),
        seed=seed,
        world=8,
        source="src",
        inventory=INVENTORY,
        screen="screen",
        long_dev=LONG_DEV,
    )
    save(out / "run.json", dict(**info, requested=recipe.steps))
    checks = [dict(values=4, max_abs=0)] * 8
    save(out / "replay-16384.json", dict(step=2, checks=checks))
    for i in range(1, 129):
        row = dict(
            step=i,
            width=16384,
            batch=32,
            hours=hours * i / 128,
            seconds=524288 / rate,
            throughput=rate,
            peak_board_fraction=0.94,
            board_gib=75.0,
            reserved_gib=74.0,
            mean_board_fraction=0.925,
            mean_gpu_busy=0.98,
            objective=4.0,
            denoise=4.0,
            answers=5.0,
            router=0.1,
            state_loss=0.0,
            grad=0.2,
        )
        store.append(out / "training.jsonl", row)
    profile(out, 0)
    payload = out / "step-000128.pt"
    payload.write_bytes(out.name.encode())
    digest = sha(payload)
    save(
        out / "step-000128.json",
        dict(
            **info, step=128, tokens=67108864, hours=hours, cost_steps={"1.0": 128}, sha256=digest
        ),
    )
    save(out / "latest.json", dict(step=128, file=payload.name, sha256=digest))
    return out


def test_fair_profiles(tmp_path):
    a = write_run(tmp_path / "first")
    b = write_run(tmp_path / "second", rate=103.0, policy=[12, 1536, 64])
    c = write_run(tmp_path / "third", seed=43)
    assert audit.profiles([a, b], 16384)["preferred"] == "second"
    with pytest.raises(ValueError, match="different experiment"):
        audit.profiles([a, c], 16384)
    path = b / "profile-16384.json"
    save(path, dict(read(path), training_throughput=1e20))
    with pytest.raises(ValueError, match="profile mismatch"):
        audit.profiles([a, b], 16384)


def test_matched_cost_overshoot(tmp_path):
    a = write_run(tmp_path / "first")
    b = write_run(tmp_path / "second", hours=1.05)
    c = write_run(tmp_path / "third", seed=44)
    assert not audit.match([a, b], 1.0, 0.025)["within_tolerance"]
    assert audit.match([a, b], 1.0, 0.055)["within_tolerance"]
    with pytest.raises(ValueError, match="different stage"):
        audit.match([a, c], 1.0, 0.1)
    with pytest.raises(ValueError, match="duplicate run"):
        audit.match([a, a], 1.0, 0.1)
    with pytest.raises(ValueError, match="crossing"):
        audit.match([a, b], 2.0, 0.1)
    (a / "step-000128.pt").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="digest"):
        audit.match([a, b], 1.0, 0.1)


def test_semantics():
    from types import SimpleNamespace

    import numpy as np

    x = np.zeros(160, dtype=int)
    x[16:24] = x[48:56] = x[120:128] = np.arange(8)
    x[56:60] = x[128:132] = np.arange(4) + 50
    audit.verify_binding("update", x, 128, 132, [48], [16, 48], None, 0)
    with pytest.raises(ValueError, match="obsolete"):
        audit.verify_binding("update", x, 128, 132, [16], [16, 48], None, 0)
    x[24:32] = x[48:56] = np.arange(8) + 20
    audit.verify_binding("related", x, 128, 132, [16, 48], [16, 48], None, 0)
    x[48] += 1
    with pytest.raises(ValueError, match="intermediate"):
        audit.verify_binding("related", x, 128, 132, [16, 48], [16, 48], None, 0)
    x[48:56] = x[16:24]
    x[24] = 1
    x[56] = 2
    x[128] = 3
    decoder = SimpleNamespace(
        decode=lambda ids: {1: " x=172\n", 2: " y=844\n", 3: "1016", 4: "0"}[ids[0]]
    )
    audit.verify_binding("math", x, 128, 132, [16, 48], [16, 48], decoder, 0)
    x[128] = 4
    with pytest.raises(ValueError, match="wrong sum"):
        audit.verify_binding("math", x, 128, 132, [16, 48], [16, 48], decoder, 0)


def test_frozen_archive_cross_family_matching(tmp_path):
    a = write_run(tmp_path / "candidate")
    b = write_run(tmp_path / "control")
    for out in (a, b):
        for filename in ("run.json", "step-000128.json"):
            p = out / filename
            record = read(p)
            record["source"] = out.name
            record["release_sha256"] = "a" * 64
            if out == b:
                record["recipe"].update(model="controls", architecture={"family": "linear"})
            save(p, record)
    assert audit.match([a, b], 1.0, 0.02)["within_tolerance"]
    save(b / "run.json", dict(read(b / "run.json"), release_sha256="b" * 64))
    with pytest.raises(ValueError, match="release mismatch"):
        audit.match([a, b], 1.0, 0.02)
    save(b / "step-000128.json", dict(read(b / "step-000128.json"), release_sha256="b" * 64))
    with pytest.raises(ValueError, match="different stage"):
        audit.match([a, b], 1.0, 0.02)
