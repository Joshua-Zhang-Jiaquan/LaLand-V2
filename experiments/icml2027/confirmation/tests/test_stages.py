import pytest

from evaluation.tests.test_development import shard
from confirmation import stages as s


def report(cap, fail=None, *, unrouted=False):
    data = shard("ar" if unrouted else "diffusion", span=cap)
    api = s.development
    if unrouted:
        api = s.controls
        data.update(family="linear", region_metric="unavailable")
    for row in data["rows"] + data["constructed"]:
        for key in ("source", "suffix"):
            row[key] = s.digest(row[key])
        if row["domain"] == fail:
            row["short"]["nll"] *= 1.021
    for trial in data["trials"]:
        slots = cap // (256 if cap == 524288 else 128) - 3
        trial.update(
            source=s.digest([cap, trial["source"]]),
            gap=cap - 52 - 128 * int((0.5 + trial["id"] % 10) / 10 * slots),
        )
        if unrouted:
            trial.update(dict.fromkeys(s.controls.ROUTE_FIELDS))
        if fail == "net":
            trial["exact"] = trial["removed"]
        elif fail == "region":
            trial["region_hit"] = int(trial["id"] < 13)
    out = api.aggregate([data])
    out.update(world=8, promotion=fail is None)
    return out


def chain(*, unrouted=False):
    baseline = report(s.CAPS[0], unrouted=unrouted)
    rows = []
    for i, width in enumerate(s.CAPS):
        replay = dict(
            step=s.STARTS[i] + 1,
            execution_sha256=s.digest(["execution", i]),
            checks=[
                dict(
                    values=33,
                    max_abs=0.0,
                    loss_differences=dict.fromkeys(
                        ("objective", "denoise", "answers", "router", "state_loss", "grad"), 0.0
                    ),
                )
                for _ in range(8)
            ],
        )
        timed = [
            dict(
                stage=i,
                step=s.STARTS[i] + j,
                batch=32 if not i else 16,
                width=width,
                hours=1.0 + j * 0.01,
                objective=2.0,
                denoise=1.0,
                answers=1.0,
                router=0.0,
                grad=0.1,
                state_loss=0.0,
                seconds=3.0,
                throughput=1.0,
                peak_board_fraction=0.8,
                mean_board_fraction=0.7,
                mean_gpu_busy=None,
                board_gib=60.0,
                reserved_gib=59.0,
            )
            for j in range(120)
        ]
        step = s.ENDS[i]
        rows.append(
            dict(
                width=width,
                step=step,
                positions=s.decision.exposure(step)["positions"],
                checkpoint=s.digest(["checkpoint", i]),
                profile=s.summarize(timed, i),
                replay=replay,
                measurements=timed,
                execution_sha256=replay["execution_sha256"],
                development=report(width, unrouted=unrouted),
                check_131072=report(131072, unrouted=unrouted) if i in (1, 3) else None,
            )
        )
    return dict(
        protocol=s.PROTOCOL,
        seed=42,
        source=s.digest("trainer"),
        variant=s.digest("variant"),
        tokenizer=s.TOKENIZER,
        schedule=s.schedule_id(),
        inventory=s.INVENTORY,
        order=s.digest("order"),
        step128=baseline,
        stages=rows,
    )


def replay(packet):
    return s.review(packet, expected_sha256=s.digest(packet))


@pytest.mark.parametrize("unrouted", [False, True])
def test_full_ascending_and_aligned_exposure(unrouted):
    packet = chain(unrouted=unrouted)
    result = replay(packet)
    assert result["passed"] and result["complete"]
    assert [r["width"] for r in result["checked"]] == list(s.CAPS)
    assert result["checked"][0]["positions"] == 4631035904 + 254976
    assert result["checked"][-1]["positions"] == 10**10
    assert result["checked"][1]["check_131072"]["span"] == 131072
    assert (result["region_metric"] == "unavailable") == unrouted
    assert not replay(dict(packet, stages=packet["stages"][:2]))["complete"]


def test_repeated_or_skipped_cap_and_forged_rows_fail():
    p = chain()
    for bad in ([0, 2], [1, 0], [0, 1, 1]):
        with pytest.raises(ValueError, match="order"):
            replay(dict(p, stages=[p["stages"][i] for i in bad]))
    p["stages"][3]["check_131072"] = None
    with pytest.raises(ValueError, match="128K"):
        replay(p)
    p["stages"][1]["check_131072"]["domains"]["math"]["short"]["nll"] += 1.0
    with pytest.raises(ValueError, match="aggregate"):
        replay(p)


@pytest.mark.parametrize("failure", ["math", "qa", "region", "net"])
def test_stage_failure_rejects_continuation(failure):
    p = chain()
    row = p["stages"][1]
    row["check_131072"] = report(131072, failure)
    row["development"]["promotion"] = False
    short = replay(dict(p, stages=p["stages"][:2]))
    assert short["stopped"] and not short["passed"]
    with pytest.raises(ValueError, match="continued"):
        replay(p)


def test_replay_and_profile_rejections():
    p = chain()
    with pytest.raises(ValueError, match="unverified"):
        s.review(p, expected_sha256="0" * 64)
    row = p["stages"][0]
    row["replay"]["checks"].pop()
    with pytest.raises(ValueError, match="replay"):
        replay(p)
    row["measurements"][24]["seconds"] = -0.1
    with pytest.raises(ValueError, match="profile"):
        replay(p)


def test_profile_headroom_differs_from_worker_language_flag():
    packet = chain()
    r = packet["stages"][0]
    r["measurements"][24]["peak_board_fraction"] = 0.968
    r["profile"] = s.summarize(r["measurements"], 0)
    out = replay(dict(packet, stages=[r]))
    assert out["stopped"] and out["checked"][0]["boundary"]["passed"]
    assert not out["checked"][0]["profile"]["safe_headroom"]
    with pytest.raises(ValueError, match="continued"):
        replay(packet)
