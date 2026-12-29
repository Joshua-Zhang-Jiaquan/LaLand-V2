import pytest
import torch
from positive_online import stream
from mass_replay import Adaptive
from mass_replay.stress import signed


def test_large_values_can_escape_the_mass_guard():
    assert signed() == dict(exact=24, alarm=False, mass=24.0, adaptive=0.0, batch=24.0)


@pytest.mark.parametrize("gates", [False, True])
def test_native_fast_path_without_older_pages(gates):
    raw = stream.sample(32, 4, gates)
    cuts = [
        (i, i + 8, torch.arange(i, i + 8, 2), torch.full((1, 4, 2), -1)) for i in range(0, 32, 8)
    ]
    truth = stream.readout(raw, cuts, 16, native=True)
    op = Adaptive()
    rows = []
    for start, stop, _, ids in cuts:
        k, v, *fw = [x[:, start:stop] for x in raw]
        f, w = fw or (None, None)
        rows.append(op.step(k, v, ids, forget=f, write=w))
    bank = tuple(torch.cat(col, 1) for col in zip(*rows, strict=True))
    assert all(torch.equal(a, b) for a, b in zip(bank, truth, strict=True))
    for a, b in zip(
        torch.autograd.grad(bank[0].sum(), raw),
        torch.autograd.grad(truth[0].sum(), raw),
        strict=True,
    ):
        assert torch.equal(a, b)
    assert (op.calls, op.repairs, op.work["summary_input_pages"]) == (16, 0, 0)


def test_late_first_alarm_only_catches_up_once():
    op = Adaptive()
    k = torch.zeros((1, 8, 1, 16, 2))
    for i in range(8):
        ids = torch.full((1, 4, 2), -1)
        if i in (5, 7):
            ids[:, 2, 0] = 0
        w = torch.full((1, 8, 1, 4, 1), 0.0002)
        if not i:
            w[:, 0] = 1.0
        op.step(k, k, ids, write=w)
        assert op.work["summary_input_pages"] == (0 if i < 5 else (48 if i < 7 else 64))
    assert op.work["max_catchup_pages"] == 48
    assert op.repairs == op.work["queries"] == 2
    assert op.work["repair_cuts"] == 2


def test_validation_and_reuse_after_rejected_input():
    k = torch.zeros((1, 4, 1, 16, 2))
    good = torch.full((1, 2, 2), -1)
    op = Adaptive()
    for bad in (None, good.float(), good[..., :1], good - 1, good + 1, good + 2, good + 3):
        with pytest.raises(ValueError):
            op.step(k, k, bad)
    for name, bad in (("forget", 0.79), ("write", 0.0), ("write", 1.1), ("write", float("nan"))):
        with pytest.raises(ValueError):
            op.step(k, k, good, **{name: torch.full((1, 4, 1, 4, 1), bad)})
    for n in (0, 3):
        with pytest.raises(ValueError):
            op.step(k[:, :n], k[:, :n], good)
    assert op.calls == 0
    op.step(k, k, good)
    with pytest.raises(ValueError):
        op.step(k.bfloat16(), k.bfloat16(), good)
    with torch.no_grad(), pytest.raises(ValueError):
        op.step(k, k, good)
    assert op.calls == 2


@pytest.mark.parametrize(
    "route,repairs,cuts,maximum", [("delayed", 1, 1, 16), ("frequent", 6, 2, 8)]
)
def test_catchup_measurement(route, repairs, cuts, maximum):
    from mass_replay.benchmark import compare

    row = compare(16, 8, True, route)
    w = row["work"]
    assert w["repairs"] == repairs
    assert w["repair_cuts"] == cuts
    assert w["max_catchup_pages"] == maximum
    assert w["calls"] == 8 and w["summary_input_pages"] == 16 and w["empty"] == 1
    assert all(len(x["ms"]) == 6 for x in row["checks"].values())
    assert row["checks"]["adaptive"]["gradient_max_l2"] < 2e-4


def test_positive_synthetic_write_weights_below_the_learned_floor():
    # Keep the original 256-page distribution exactly. The training head still floors its gates.
    raw = stream.sample(256, 64, True)
    low = raw[-1] < 1e-4
    assert int(low.sum()) == 3 and bool((raw[-1] > 0).all())
    index = int(low.nonzero()[0, 1]) // 8 * 8
    k, v, f, w = [x[:, index : index + 8] for x in raw]
    ids = torch.full((1, 4, 2), -1)
    state = Adaptive().step(k, v, ids, forget=f, write=w)[0]
    assert torch.isfinite(state).all()
    assert all(torch.isfinite(g).all() for g in torch.autograd.grad(state.sum(), (k, v, f, w)))
