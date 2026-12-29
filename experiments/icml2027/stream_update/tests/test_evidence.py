from types import SimpleNamespace
import pytest
import torch

from long_training import contract as c
from stream_update import evidence as e, state
from stream_update.adapter import CpuAutocast, Update

PINS = {"state_bytes": 12345, "tensors": 2, "min_allocated_bytes": 15 << 30}
ADDRESSES = [c.digest(i) for i in range(120)]


def checkpoint(n):
    return dict(
        step=n,
        parameter_tensors=2,
        groups=c.digest("p"),
        model=c.digest(n),
        moments=c.digest(["m", n]) if n else None,
        gradients=c.digest(["g", n]) if n else None,
    )


def arm(name, run="one", index=0):
    rows = []
    sec = 2.0 if name == "original" else 1.8
    for j in range(1, 121):
        rows.append(
            dict(
                step=j,
                width=16384,
                batch=32,
                packed=None,
                input_sha256=ADDRESSES[j - 1],
                grad=1.0,
                objective=4.0,
                answers=4.0,
                answer_count=512,
                denoise=4.0,
                router=0.0,
                background=0.0,
                state_loss=0.0,
                lr=e.learning_rates()[j - 1],
                seconds=sec,
                throughput=e.POSITIONS / sec,
                peak_board_fraction=0.95,
                mean_board_fraction=0.93,
                mean_gpu_busy=0.97,
                allocated_gib=70.0,
                reserved_gib=74.0,
                board_gib=76.0,
            )
        )
    start = (1 + index * 500) * 10**9
    return dict(
        software=PINS,
        version=e.VERSION,
        allocation=c.digest(run),
        deadline=10000,
        mode=name,
        rows=rows,
        state=dict(
            initial=checkpoint(0),
            one=checkpoint(1),
            restored=dict(checkpoint(1), gradients=None),
            two=checkpoint(2),
            repeated=checkpoint(2),
            final=checkpoint(120),
        ),
        replayed=dict(rows[1]),
        snapshot=dict(bytes=12348, sha256=c.digest([run, name])),
        start_ns=start,
        duration_ns=300 * 10**9,
        end_ns=start + 300 * 10**9,
        bf16=True,
        row_casts=None if name == "original" else [484] * 8,
        cuda_uuid_sha256=[c.digest(i) for i in range(8)],
        devices=[
            dict(rank=i, device="NVIDIA H100", capability=[9, 0], total_bytes=80 * 2**30)
            for i in range(8)
        ],
    )


def test_independent_reverse():
    a = [arm("original"), arm("reuse", index=1)]
    b = [arm("reuse", "two", 2), arm("original", "two", 3)]
    out = e.replicate(a, b, PINS, ADDRESSES)
    assert out["time_criterion_repeated"] and not out["approved"]
    for group in out["trials"]:
        assert group["fractional_speedup"] == pytest.approx(1 / 9)
        assert group["block_interval95"] == pytest.approx([1 / 9] * 2)
    with pytest.raises(ValueError, match="reversed"):
        e.replicate(a, a, PINS, ADDRESSES)
    with pytest.raises(ValueError, match="reversed"):
        e.replicate(a, [arm("reuse", "two"), arm("original", "two", 1)], PINS, ADDRESSES)
    # Slower timings are valid observations and still reported.
    for row in [*b[0]["rows"], b[0]["replayed"]]:
        row.update(seconds=2.25, throughput=e.POSITIONS / 2.25)
    assert not e.replicate(a, b, PINS, ADDRESSES)["time_criterion_repeated"]


@pytest.mark.parametrize(
    "fault",
    [
        "digest",
        "grad",
        "empty",
        "missing",
        "casts",
        "board",
        "instant",
        "mean",
        "rank",
        "duplicate",
        "duration",
        "input",
        "wrong_order",
        "signed",
        "timing",
        "lr",
        "time",
        "payload",
        "duplicate_snapshot",
        "allocated",
        "deadline",
        "wall_skew",
        "mixed_deadline",
    ],
)
def test_reject_malformed_evidence(fault):
    a = arm("original")
    b = arm("reuse", index=1)
    if fault == "digest":
        b["state"]["one"]["model"] = c.digest(500)
    elif fault == "grad":
        b["state"]["final"]["gradients"] = c.digest(555)
    elif fault == "empty":
        b["state"]["final"]["model"] = b["state"]["one"]["model"]
    elif fault == "missing":
        b["rows"].pop()
    elif fault == "casts":
        b["row_casts"][0] = 483
    elif fault == "board":
        b["rows"][0]["peak_board_fraction"] = 0.968
    elif fault == "instant":
        b["replayed"]["grad"] += 1
    elif fault == "mean":
        b["rows"][-1]["mean_gpu_busy"] = float("nan")
    elif fault == "rank":
        b["devices"][1]["rank"] = 0
    elif fault == "duplicate":
        b["cuda_uuid_sha256"][2] = b["cuda_uuid_sha256"][1]
    elif fault == "duration":
        b["duration_ns"] = 1
    elif fault == "input":
        b["rows"][5]["input_sha256"] = ADDRESSES[2]
    elif fault == "wrong_order":
        b["start_ns"] = a["start_ns"]
        b["end_ns"] = a["end_ns"]
    elif fault == "signed":
        b["rows"][2]["state_loss"] = -0.0
    elif fault == "timing":
        b["rows"][25]["seconds"] = 0
    elif fault == "lr":
        b["rows"][-1]["lr"] += 0.001
    elif fault == "time":
        b["rows"][2]["throughput"] = 0
    elif fault == "deadline":
        a["deadline"] = b["deadline"] = 1000
    elif fault == "wall_skew":
        a["end_ns"] = b["start_ns"]
        a["duration_ns"] = a["end_ns"] - a["start_ns"] + 1
    elif fault == "mixed_deadline":
        b["deadline"] += 1
    elif fault == "allocated":
        b["replayed"]["allocated_gib"] = 1
    elif fault == "duplicate_snapshot":
        b["snapshot"] = a["snapshot"]
    elif fault == "payload":
        b["snapshot"]["bytes"] -= 100
    with pytest.raises(ValueError):
        e.compare([a, b], PINS, ADDRESSES)


@pytest.mark.parametrize(
    "field,value",
    [("lr", 0.1), ("objective", 3.0), ("router", 0.1), ("state_loss", 1e-5), ("grad", 0.0)],
)
def test_no_joint_recipe_drift(field, value):
    pair = [arm("original"), arm("reuse", index=1)]
    for v in pair:
        v["rows"][97][field] = value
    with pytest.raises(ValueError):
        e.compare(pair, PINS, ADDRESSES)


def test_wrong_common_tensor_inventory():
    v = arm("reuse")
    for s in v["state"].values():
        s["parameter_tensors"] = 1
    with pytest.raises(ValueError, match="parameter drift"):
        e.validate(v, PINS, ADDRESSES)


def test_full_digest_checks_nonsampled_values_and_dtype():
    x = torch.zeros(2048)
    d = state.fingerprint({"row": x}, chunk=30)
    assert d == state.fingerprint({"row": x}, chunk=1 << 15)
    for y in (x.double(), x.reshape(32, 64)):
        assert d != state.fingerprint({"row": y})
    x[123] = -0.0
    assert d != state.fingerprint({"row": x})
    x[512] = torch.nan
    with pytest.raises(ValueError):
        state.fingerprint({"row": x})


def test_nonfinite_or_incomplete_moments_are_rejected():
    m = torch.nn.Linear(4, 4)
    opt = torch.optim.AdamW(m.parameters(), fused=False)
    before = state.state(m, opt, 0, False)
    m(torch.ones(1, 4)).sum().backward()
    opt.step()
    after = state.state(m, opt, 1, True)
    assert before["model"] != after["model"]
    opt.zero_grad(set_to_none=True)
    assert state.state(m, opt, 1, False) == dict(after, gradients=None)
    opt.state[m.weight]["exp_avg"][0, 0] = float("nan")
    with pytest.raises(ValueError):
        state.state(m, opt, 1, False)


def test_backend_isolation():
    with pytest.raises(ValueError):
        CpuAutocast.autocast("cuda", dtype=torch.bfloat16, enabled=True, cache_enabled=False)
    trial = Update(None, reuse=True, cpu=False)
    with pytest.raises(ValueError):
        trial.backward(
            None, None, 0, [], 1, None, torch.device("cpu"), SimpleNamespace(policy=None), False
        )
    with pytest.raises(ValueError):
        trial.backward(
            None,
            None,
            0,
            [],
            1,
            None,
            torch.device("cuda"),
            SimpleNamespace(policy=(1, 2, 3)),
            True,
        )
