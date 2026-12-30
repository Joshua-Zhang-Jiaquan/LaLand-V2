"""Invented clocks only. No device queries or model execution."""

from copy import deepcopy

import pytest

from replica_serving.account import summarize

DEVICES = ("GPU-A", "GPU-B", "GPU-C", "GPU-D")


def clocks():
    samples = []
    prompts = [2.0, 7.0, 1.0, 4.0, 2.0]
    requests = [9.0, 10.0, 11.0, 12.0, 40.0]
    for i, latest in enumerate((5.0, 8.0, 6.0, 7.0, 30.0)):
        first = [prompts[i] + 0.25] * 4
        first[i % 4] = latest
        samples.append(
            dict(
                full_seconds=float(i + 1),
                prompt_seconds=prompts[i],
                request_seconds=requests[i],
                first_seconds=first,
                joules=[1.0, 2.0, 3.0, 4.0],
            )
        )
    return samples


def test_moving_straggler_and_all_rank_cost():
    samples = clocks()
    before = deepcopy(samples)
    r = summarize(samples, batch=8, devices=DEVICES, correct=3)
    assert samples == before and r["hardware_eligible"] is False
    assert r["device_count"] == 4 and r["generated_tokens"] == 5 * 8 * 256
    # No rank's individual median reaches the median of the per-repeat last returns.
    assert max(sorted(x["first_seconds"][i] for x in samples)[2] for i in range(4)) < 7
    assert r["ttft"] == pytest.approx(dict(p50=7.0, p95=25.6))
    assert r["request_seconds"] == pytest.approx(dict(p50=11.0, p95=34.4))
    assert r["prompt_seconds"] == pytest.approx(dict(p50=2.0, p95=6.4))
    assert r["generation_seconds"] == pytest.approx(dict(p50=8.0, p95=32.4))
    assert r["full_prefill_seconds"] == pytest.approx(dict(p50=3.0, p95=4.8))
    assert r["total_timed_seconds"] == 15 + 82
    assert r["timed_gpu_seconds"] == 4 * (15 + 82)
    assert r["full_gpu_seconds"] == 4 * 15
    assert r["request_gpu_seconds"] == 4 * 82
    assert r["generation_gpu_seconds"] == 4 * 66
    assert r["gpu_seconds_per_token"] == 4 * 82 / (5 * 8 * 256)
    assert r["generation_gpu_seconds_per_token"] == 4 * 66 / (5 * 8 * 256)
    assert r["gpu_seconds_per_correct"] == 4 * 82 / (5 * 3)
    assert r["group_joules"] == dict(p50=10.0, p95=10.0)
    assert r["group_watts"] == pytest.approx(dict(p50=10 / 11, p95=1 + 0.8 * (10 / 9 - 1)))
    assert r["total_group_joules"] == 50 and r["mean_group_watts"] == 50 / 82


@pytest.mark.parametrize("correct", [None, 0, 1])
def test_single_device_and_correct_denominators(correct):
    samples = [
        dict(
            full_seconds=3.0,
            prompt_seconds=2.0,
            request_seconds=10.0,
            first_seconds=[3.0],
            joules=[20.0],
        )
        for _ in range(5)
    ]
    r = summarize(samples, batch=1, devices=DEVICES[:1], correct=correct)
    assert r["correct_per_batch"] == correct and r["hardware_eligible"] is False
    assert r["gpu_seconds_per_correct"] == (10.0 if correct else None)
    assert r["gpu_seconds_per_token"] == 10 / 256
    assert r["generation_gpu_seconds_per_token"] == 8 / 256
    assert r["timed_gpu_seconds"] == 65
    assert r["mean_group_watts"] == 2.0


def test_one_missing_reading_withholds_the_group_energy():
    samples = clocks()
    samples[3]["joules"][2] = None
    r = summarize(samples, batch=8, devices=DEVICES)
    assert r["request_gpu_seconds"] == 328
    for key in ("group_joules", "group_watts", "total_group_joules", "mean_group_watts"):
        assert r[key] is None
    samples[4]["joules"][0] = float("nan")
    with pytest.raises(ValueError):
        summarize(samples, batch=8, devices=DEVICES)


@pytest.mark.parametrize(
    "bad",
    [
        dict(batch=2),
        dict(batch=True),
        dict(batch=8.0),
        dict(batch=1),
        dict(devices=DEVICES[:3]),
        dict(devices=list(DEVICES)),
        *(dict(devices=(*DEVICES[:3], x)) for x in ("GPU-A", "gpu-b", None, "", "  ", "GPU-C ")),
        *(dict(correct=x) for x in (-1, 9, False, 1.0)),
    ],
)
def test_invalid_group_or_grade(bad):
    with pytest.raises(ValueError):
        summarize(clocks(), **(dict(batch=8, devices=DEVICES) | bad))


@pytest.mark.parametrize(
    "key,value",
    [
        ("full_seconds", 0.0),
        ("full_seconds", True),
        ("full_seconds", 2),
        ("full_seconds", float("inf")),
        ("prompt_seconds", -1.0),
        ("prompt_seconds", 9.0),
        ("request_seconds", float("nan")),
        ("request_seconds", 4.0),
        ("first_seconds", [3.0] * 3),
        ("first_seconds", (3.0,) * 4),
        ("first_seconds", [3.0, 2.0, 4.0, 5.0]),
        ("first_seconds", [3.0, 10.0, 4.0, 5.0]),
        ("first_seconds", [3.0, float("nan"), 4.0, 5.0]),
        ("joules", [1.0] * 3),
        ("joules", [None, 0.0, 1.0, 1.0]),
        ("joules", [None, -1.0, 1.0, 1.0]),
        ("joules", [None, False, 1.0, 1.0]),
        ("joules", [1.0e308] * 4),
        ("full_seconds", 1.0e308),
    ],
)
def test_malformed_clock_or_energy(key, value):
    samples = clocks()
    samples[0][key] = value
    with pytest.raises(ValueError):
        summarize(samples, batch=8, devices=DEVICES)


def test_partial_or_extra_reports():
    samples = clocks()
    for bad in (samples[:-1], samples + samples[:1], tuple(samples)):
        with pytest.raises(ValueError):
            summarize(bad, batch=8, devices=DEVICES)
    samples[-1]["extra"] = True
    with pytest.raises(ValueError):
        summarize(samples, batch=8, devices=DEVICES)
    del samples[-1]["extra"], samples[-1]["first_seconds"]
    with pytest.raises(ValueError):
        summarize(samples, batch=8, devices=DEVICES)
