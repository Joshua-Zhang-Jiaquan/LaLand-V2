import pytest
import torch

from laland.hl_checkpoint import exclusive, model_at, publish_pair, verify
from laland.hl_config import ownership, recipe
from laland.hl_export import export
from laland.hl_model import Pair
from laland.hl_objective import Objective
from laland.hl_release import validate_rows


def checkpoint(out, step):
    model = Pair(recipe("tiny"))
    run = dict(config=model.config, history=True, variant="iterative", world=1)
    state = Objective(model).state_dict()
    return model, publish_pair(
        out,
        run,
        step,
        state,
        {"cursor": step * 2, "rng": torch.get_rng_state()},
        ownership(model),
        1.0,
    )


@torch.no_grad()
def test_recover_export_and_guard(tmp_path):
    model, path = checkpoint(tmp_path, 1)
    x = torch.randint(101, (1, 27))
    expected = model.eval()(x)
    export(path, tmp_path / "serve")
    for p in (path, tmp_path / "serve"):
        restored, _ = model_at(p)
        assert torch.equal(expected, restored(x))
    assert sorted(i.name for i in (tmp_path / "serve").iterdir()) == [
        "H.pt",
        "L.pt",
        "complete.json",
    ]
    _, second = checkpoint(tmp_path, 2)
    (path / "H.pt").write_bytes((second / "H.pt").read_bytes())
    with pytest.raises(ValueError, match="mixed"):
        verify(path)
    (second / "rank-0.pt").unlink()
    with pytest.raises(FileNotFoundError):
        verify(second, training=True)


def test_incomplete(tmp_path):
    with exclusive(tmp_path, "test"):
        with pytest.raises(RuntimeError):
            with exclusive(tmp_path, "other"):
                pass
    m, path = checkpoint(tmp_path, 1)
    with pytest.raises(RuntimeError):
        publish_pair(tmp_path, {}, 2, {}, {}, ownership(m), 1.0)
    assert not (tmp_path / "step-00000002/complete.json").exists()
    assert verify(path, training=True)["step"] == 1


def test_receipt():
    run = dict(variant="slow", branch=0, velocity=False)
    rows = [
        dict(
            attempt="x",
            step=i,
            restored=i - 1 if i == 2 else None,
            seconds=1,
            tokens_per_second=32,
            positions=32,
            active_targets=29,
            ce=1.0,
            peak_reserved=10,
            grad=dict(L=1, H=1, interface=1),
            gate=0.05,
            teacher_positions=0,
            aux=0,
            validation=dict(english=1.2),
        )
        for i in (1, 2)
    ]
    validate_rows(rows, run, 2)
    for field, value in [
        ("seconds", 0),
        ("restored", None),
        ("peak_reserved", 71 * 2**30),
        ("attempt", "another"),
    ]:
        with pytest.raises(ValueError):
            validate_rows([rows[0], dict(rows[1], **{field: value})], run, 2)
