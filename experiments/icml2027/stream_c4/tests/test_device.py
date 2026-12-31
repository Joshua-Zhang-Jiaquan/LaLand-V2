"""Generated records exercise the refusal and comparison paths without GPU access."""

import time
from copy import deepcopy
from dataclasses import asdict

import pytest
from stream_c4 import optimizer_device as d


def facts():
    assert d.starting_state()["step"] == 8954
    assert d.original()["all"]["clipped"] == 81
    assert d.original()["verification"]["min_norm"] > 1
    assert d.original()["timed"]["linked_positions"] == 25090


def test_active_production_labels_and_device_guard(monkeypatch):
    facts()
    monkeypatch.setattr(d.dist, "is_initialized", lambda: False)
    ticket = d.Attempt("0" * 64, d.code(), 2000000000, "proof", 0)
    with pytest.raises(ValueError, match="NCCL"):
        d.trial(None, None, ticket)
    assert not d.USED
    for a in ("", None, "Z" * 64):
        with pytest.raises(ValueError):
            d.Attempt(a, d.code(), 2000000000, "proof", 0).check()
    with pytest.raises(ValueError):
        d.Attempt("0" * 64, "0" * 64, 2000000000, "proof", 0).check()


def study(monkeypatch):
    schedule = [
        dict(step=k, answer_count=248, roles=[1, 0, 0, 0, 0, 1, 1, 1], lr=0.001)
        for k in range(8955, 9075)
    ]
    s = d.digest(schedule)
    monkeypatch.setattr(
        d, "original", lambda: {"sequence": s, "all": {"losses": "1" * 64}}
    )
    ticket = d.code()
    boards = [str(i) * 64 for i in range(8)]
    origin = dict(
        boards=boards,
        source=ticket,
        hardware="a" * 64,
        clock_id="c" * 64,
        training_plan=d.restore.materials.PIN,
        sequence=s,
    )
    pre = d.starting_state()

    def final(step):
        return dict(
            pre, step=step, gradients="2" * 64, model="b" * 64, moments="c" * 64
        )

    row = dict(
        width=65536,
        batch=16,
        packed=None,
        lr=0.001,
        answer_count=248,
        denoise=4.0,
        answers=4.0,
        router=0.0,
        state_loss=0.0,
        background=0.5,
        objective=4.0,
        grad=1.5,
    )

    def profile(i, proof=None):
        is_proof = proof is None
        steps = 2 if is_proof else 120
        begin = 10.0 + 5000 * i + (0 if is_proof else 50000)
        mode = d.pair.ORDER[i]
        cost = {"native": 10, "cast": 9, "retain": 8, "both": 6}[mode]
        m = dict(
            seconds=cost,
            throughput=d.updates.POSITIONS / cost,
            allocated_gib=7,
            reserved_gib=8,
            board_gib=9,
            peak_board_fraction=0.1125,
            mean_board_fraction=0.1,
        )
        checks = (
            [dict(post=final(t), pre_clip="3" * 64, loss=row) for t in [8955, 8956]]
            if is_proof
            else []
        )
        return dict(
            attempt=asdict(
                d.Attempt(
                    "1" * 64, ticket, 2000000000, "proof" if is_proof else "timed", i
                )
            ),
            mode=mode,
            origin=origin,
            proof=proof,
            nonce=d.digest((i, is_proof)),
            begin=begin,
            end=begin + 3000,
            initial=pre,
            at_two=final(8956),
            final=final(8954 + steps),
            checks=checks,
            metrics=[m.copy() for _ in range(steps)],
            clock=[
                [[begin + j * 20 + 1, begin + j * 20 + 1 + cost] for _ in range(8)]
                for j in range(steps)
            ],
            schedule=schedule,
            losses=[row.copy() for _ in range(steps)],
            scores=[d.digest(row)] * steps,
        )

    proofs = [profile(i) for i in range(8)]
    cert = d.group(proofs, "proof")
    timings = [profile(i, cert) for i in range(8)]
    samples = [
        [(t[0][0] + 1, b, 0.8, 450.0, 10.0) for t in timing["clock"] for b in boards]
        for timing in timings
    ]
    return (
        proofs,
        timings,
        [
            dict(attempt=t["attempt"], clock_id=origin["clock_id"], samples=points)
            for t, points in zip(timings, samples, strict=True)
        ],
    )


def test_proof_then_measurement(monkeypatch):
    data = study(monkeypatch)
    result = d.comparison(*data)
    assert result["credited_hours"] == 0 and result["requires_external_accounting"]
    assert result["synchronized_updates"]["modes"]["both"]["ratio"] == 10 / 6
    assert result["treatments"][7]["monitor"]["samples"] == 800
    assert result["treatments"][0]["warmup"] == 200
    assert not result["history_match"]


def test_refuse_drift_and_incomplete_receipts(monkeypatch):
    proofs, timings, samples = study(monkeypatch)
    cert = d.group(proofs, "proof")
    for fn in (
        lambda r: r["checks"][0].update(pre_clip="a" * 64),
        lambda r: r["checks"][0]["post"].pop("groups"),
        lambda r: r["clock"][0][2].__setitem__(1, 100000.0),
        lambda r: r["metrics"][1].update(peak_board_fraction=0.97),
        lambda r: r["origin"]["boards"].reverse(),
        lambda r: r["losses"][0].update(answer_count=123),
        lambda r: r.update(nonce=proofs[0]["nonce"]),
        lambda r: r.update(mode="cast"),
        lambda r: r.update(initial={}),
        lambda r: r["at_two"].update(moments="4" * 64),
        lambda r: r["attempt"].update(deadline=2000000001),
    ):
        changed = proofs.copy()
        changed[3] = deepcopy(proofs[3])
        fn(changed[3])
        with pytest.raises(ValueError):
            d.group(changed, "proof")
    with pytest.raises(ValueError):
        d.group(proofs[:-1], "proof")
    with pytest.raises(ValueError):
        d.group(timings, "timed", "0" * 64)
    timed = deepcopy(timings)
    timed[7]["checks"] = proofs[0]["checks"]
    with pytest.raises(ValueError):
        d.group(timed, "timed", cert)
    samples[2]["clock_id"] = "0" * 64
    with pytest.raises(ValueError, match="monitor"):
        d.comparison(proofs, timings, samples)
    samples[2]["clock_id"] = timings[2]["origin"]["clock_id"]
    samples[1]["samples"] = samples[1]["samples"][8 * 21 :]
    with pytest.raises(ValueError):
        d.comparison(proofs, timings, samples)


def test_native_timer_captures_each_update_separately():
    capture = d.Capture(_two_readings)
    for _ in range(2):
        output = capture()
        assert capture.stats == output
        assert len(capture.times) == 2
        assert output["elapsed"] == capture.times[1] - capture.times[0]


def _two_readings():
    start = time.monotonic()
    return {"elapsed": time.monotonic() - start}


def test_board_uuid_and_ddp():
    from types import SimpleNamespace

    u = "f234bfb1-4e49-425e-a874-a05554e1d25b"
    assert d.board_id(u) == d.board_id("GPU-" + u.upper())
    d.fixed(SimpleNamespace(_has_rebuilt_buckets=False))
    with pytest.raises(ValueError, match="reduction"):
        d.fixed(SimpleNamespace(_has_rebuilt_buckets=True))
