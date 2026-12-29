import pytest
import torch

import model
from evaluation import serving as s


def test_cpu_timers_have_no_gpu_claims():
    torch.manual_seed(55)
    m = model.LaLaLanD(model.tiny(True)).eval()
    x = torch.randint(96, (8, 128))
    result = s.measure(m, x, checkpoint="a" * 64, repeats=2, limit=32, references=x[:, :4])
    assert len(result["samples"]) == 2 and result["request_tokens"] == 96
    assert result["summary"]["gpu_seconds_per_token"] is None
    assert result["summary"]["board_joules"] is None
    assert (
        result["summary"]["request_seconds"]["p95"] >= result["summary"]["request_seconds"]["p50"]
    )
    assert result["peak_allocated_bytes"] is None
    assert result["summary"]["correct_per_batch"] in range(9)
    with pytest.raises(ValueError):
        s.measure(m, x, checkpoint="a" * 64, repeats=1, limit=128)


@pytest.mark.parametrize("family", ["sparse", "window", "indexed"])
def test_separate_instrumented_replay(family):
    pytest.importorskip("controls.meter")
    import architecture, controls

    torch.manual_seed(912)
    if family == "indexed":
        m = architecture.build_model(architecture.preset("tiny", retrieval="indexed"))
    else:
        m = controls.build_model(controls.preset("tiny", family=family))
    results = s.measure(
        m.eval(), torch.randint(96, (1, 256)), checkpoint="b" * 64, repeats=1, limit=32
    )
    assert results["meter"]["committed_tokens"] == 256
    assert results["meter"]["state_host_bytes"] > 0
    if family != "window":
        assert results["meter"]["index_capacity"] > 0


def cells(checkpoint, scale=1.0):
    # Synthetic timing records only. No accelerator invocation.
    out = []
    for n in s.CAPS:
        for batch in (1, 8):
            duration = scale * n / 16384.0
            row = dict(
                full_prefill_seconds=duration,
                request_seconds=2 * duration,
                ttft=1.125 * duration,
                prompt_seconds=duration,
                generation_seconds=duration,
                board_joules=None,
                board_watts=None,
            )
            out.append(
                dict(
                    version=s.VERSION,
                    checkpoint=checkpoint,
                    hardware=dict(device="H100 fixture", gpus=1, precision="bf16"),
                    workload=s.digest([batch, n]),
                    span=n,
                    batch=batch,
                    request_tokens=n - 256,
                    output_tokens=256,
                    samples=[row],
                    repeats=1,
                    warmups=1,
                    meter=None,
                    summary=s.summary([row], batch, 256, 0, True),
                )
            )
    return out


def test_full_grid_reconciliation_cost_limit_and_scaling():
    a, b = "a" * 64, "b" * 64

    def check(first, second):
        return s.compare(first, second, candidate_sha256=a, control_sha256=b)

    report = check(cells(a, 1.30), cells(b))
    assert report["within_serving_budget"] and not report["power_available"]
    assert report["prefill_exponents"]["8"]["candidate"] == pytest.approx(1.0)
    assert not check(cells(a, 1.31), cells(b))["within_serving_budget"]
    with pytest.raises(ValueError):
        check(cells(a)[1:], cells(b))
    for key, value in (("workload", "f" * 64), ("checkpoint", b), ("request_tokens", 32)):
        wrong = cells(a)
        wrong[0][key] = value
        with pytest.raises(ValueError):
            check(wrong, cells(b))
    wrong = cells(a)
    wrong[0]["summary"]["gpu_seconds_per_token"] *= 0.90
    with pytest.raises(ValueError):
        check(wrong, cells(b))
