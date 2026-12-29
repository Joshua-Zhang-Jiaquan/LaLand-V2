"""Independent operation and byte-count checks for sampled execution telemetry."""

import pytest
import torch
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile
from torch.utils.checkpoint import checkpoint

from training import execution
from training.train import optimizer


def _run(trace, checkpointed=False):
    g = torch.Generator().manual_seed(23)

    def leaf(*shape):
        return torch.randn(*shape, generator=g, requires_grad=True)

    x, w = leaf(2, 3), leaf(3, 5)
    a, b = leaf(2, 4, 3), leaf(2, 3, 5)
    with execution.section(trace, "forward"):
        if checkpointed:
            y = checkpoint(lambda left, right: F.silu(left @ right), x, w, use_reentrant=False)
            loss = y.sum()
        else:
            loss = (x @ w).square().sum() + (a @ b).square().sum()
    with execution.section(trace, "backward"):
        loss.backward()
    return [x.grad, w.grad]


@pytest.mark.parametrize("checkpointed", [False, True])
def test_cpu_profiler_and_hand_count(checkpointed):
    # Mirror update 2 after all one-time checkpoint imports and their own probes.
    _run(None, checkpointed)
    trace = execution.Trace(torch.device("cpu"))
    gradients = _run(trace, checkpointed)
    counted = execution.reduce_ops([dict(ops=trace.ops)])
    # Independent C++ operator telemetry. The untraced model is the control.
    with profile(activities=[ProfilerActivity.CPU], with_flops=True, record_shapes=True) as events:
        reference = _run(None, checkpointed)
    torch.testing.assert_close(gradients, reference, atol=0, rtol=0)
    measured = sum(
        event.flops for event in events.key_averages() if event.key in ("aten::mm", "aten::bmm")
    )
    # One forward and two VJP GEMMs per product. Checkpointing adds one more.
    mm = 2 * 2 * 3 * 5
    bmm = 2 * 2 * 4 * 3 * 5
    expected = 4 * mm if checkpointed else 3 * (mm + bmm)
    assert measured == expected == counted["total"]["matrix_flops"]
    assert counted["phases"]["forward"]["matrix_flops"] == (mm if checkpointed else mm + bmm)
    if checkpointed:
        assert counted["phases"]["backward_grad_enabled"]["matrix_flops"] == mm


def test_logical_state_and_rates():
    m = torch.nn.Linear(3, 5, bias=True)
    opt = optimizer(m, False)
    meter = execution.Trace(torch.device("cpu"))
    with meter.section("forward"):
        loss = m(torch.ones(2, 3)).sum()
    with meter.section("backward"):
        loss.backward()
    with meter.section("optimizer"):
        opt.step()
    local = meter.finish(m, opt)
    # Twenty FP32 parameters and gradients, two Adam moments and two step counters.
    assert local["logical_bytes"] == dict(
        parameters=80, buffers=0, gradients=80, optimizer=168, teacher=0
    )
    metrics = dict(batch=4, width=32, seconds=0.1)
    reduced = execution.combine([local, local], 2, metrics, metrics)
    # No gradient for the input. Only dW and forward contractions.
    assert reduced["total"]["matrix_flops"] == 2 * 2 * (2 * 2 * 3 * 5)
    assert reduced["phases"]["optimizer"]["scalar_flops_estimate"] == 2 * (13 * 15 + 12 * 5)
    observed = dict(
        width=32,
        first=21,
        training_throughput=1280,
        peak_board_gib=72.0,
        mean_board_fraction=0.91,
        mean_gpu_busy=0.93,
    )
    rates = execution.rates(reduced, observed)
    assert rates["estimated_global_matrix_tflops"] == pytest.approx(240 * 10 / 1e12)
    assert rates["estimated_per_gpu_matrix_tflops"] == pytest.approx(120 * 10 / 1e12)


def test_special_functions_and_coverage():
    trace = execution.Trace(torch.device("cpu"))
    x = torch.ones(2, 4)
    with trace.section("forward"):
        (x * x).sum()
        F.softmax(x, dim=-1)
        torch.sigmoid(x)
        torch.erf(x)
    ops = trace.ops["forward"]
    assert ops["aten.mul"]["scalar_flops_estimate"] == 8
    assert ops["aten.sum"]["scalar_flops_estimate"] == 7
    assert ops["aten._softmax"]["scalar_flops_estimate"] == 22
    assert ops["aten.sigmoid"]["nonlinear_calls"] == 8
    assert ops["aten.erf"]["unmodeled_float_outputs"] == 8


def test_packed_dispatch_matches_independent_torch_counter():
    from model import LaLaLanD, corruption, tiny
    from torch.utils.checkpoint import set_checkpoint_early_stop
    from torch.utils.flop_counter import FlopCounterMode

    torch.manual_seed(11)
    model = LaLaLanD(tiny(True))
    ids = torch.randint(0, 96, (4, 288))
    answers = torch.zeros_like(ids, dtype=torch.bool)
    answers[-1, 128:132] = True
    noise = corruption(ids, answers, 3)

    def run(meter=None):
        model.zero_grad(set_to_none=True)
        with execution.section(meter, "forward"):
            cost, route, _ = model(ids, *noise, policy=(1, 128, 32))
            loss = cost.sum() + route.sum()
        with execution.section(meter, "backward"):
            loss.backward()

    def count():
        trace = execution.Trace(torch.device("cpu"))
        run(trace)
        return execution.reduce_ops([dict(ops=trace.ops)])["total"]["matrix_flops"]

    run()
    ordinary = count()
    with FlopCounterMode(display=False) as reference:
        run()
    assert ordinary == reference.get_total_flops()
    # The C++ profiler may log attempted kernels that stop before dispatch
    # during default checkpointing. This independent check replays every operation.
    with set_checkpoint_early_stop(False):
        complete = count()
        with profile(
            activities=[ProfilerActivity.CPU], record_shapes=True, with_flops=True
        ) as events:
            run()
    measured = sum(
        event.flops
        for event in events.key_averages()
        if event.key in ("aten::mm", "aten::bmm", "aten::addmm")
    )
    assert ordinary <= complete == measured


def test_steady_rate_receipt(tmp_path):
    from data import read, save, sha

    measured = dict(
        version=execution.VERSION,
        step=2,
        positions=524288,
        width=16384,
        world=8,
        total=dict(matrix_flops=524288 * 1200000000),
    )
    steady = dict(
        width=16384,
        first=21,
        training_throughput=70000,
        peak_board_gib=74.7,
        mean_board_fraction=0.925,
        mean_gpu_busy=0.96,
    )
    path = tmp_path / "execution-16384.json"
    save(path, measured)
    digest = sha(path)
    execution.finalize(tmp_path, steady, digest)
    report = read(tmp_path / "cost-profile-16384.json")
    assert report["estimated_per_gpu_matrix_tflops"] == 10.5
    save(path, dict(measured, step=3))
    with pytest.raises(ValueError, match="execution record"):
        execution.finalize(tmp_path, steady, digest)
