"""Close the host history over past jobs, including interstitial clean pauses."""

import copy
import json
import pytest
import state_profiles
import state_trace

import state_review as review


def write(path, obj):
    path.write_text(json.dumps(obj))
    return obj


@pytest.fixture
def chain(monkeypatch, tmp_path):
    out = tmp_path
    profile = review.digest({"frozen": True})
    monkeypatch.setattr(state_profiles, "verify", lambda *a, **kw: {"16384": profile})
    calls = []

    def trace(_, *, start, stop, end, cursor_pin):
        calls.append((start, stop, end))
        return review.digest([start, stop, end, cursor_pin])

    monkeypatch.setattr(state_trace, "verify", trace)
    prefix = {128: review.digest("accepted")}
    rows = []
    records = []
    for i in range(1, 266):
        rows.append(
            dict(
                step=i,
                tokens=review.replay.TOKENS[i],
                hours=i / 120,
                width=16384,
                batch=32,
                stage=0,
                seconds=1.0,
                throughput=524288,
                objective=2.1,
                grad=0.2,
                peak_board_fraction=0.5,
            )
        )

    def make(step, predecessors):
        horizons = [120] + [8834] * len(predecessors)
        archive = dict(past=copy.deepcopy(predecessors), horizons=horizons)
        selected = rows[:step]
        now = selected[-1]
        side = write(
            out / f"step-{step:06d}.json",
            dict(
                step=step,
                sha256=review.digest(step),
                hours=now["hours"],
                tokens=now["tokens"],
                replays={},
            ),
        )
        score = write(
            out / f"dev-{review.replay.last_milestone(step)}.json", dict(causal=3.2)
        )
        args = dict(
            out=out,
            archive=archive,
            rows=selected,
            side=side,
            prefixes=({} if step < 128 else prefix.copy()),
            canonical=None,
            latest_profile=profile,
            credit=review.recipe.schedule.counted_hours(selected),
        )
        key = review.validate_prefixes(**args)
        records.append(
            dict(
                step=step,
                update_hours=args["credit"],
                evidence=key,
                profile=profile,
                score=review.digest(score),
                gates=dict(chain=args["prefixes"].get(128)),
                canonical=None,
                cursor=review.digest(
                    dict(step=step, file=f"step-{step:06d}.pt", sha256=side["sha256"])
                ),
            )
        )
        return args

    make(120, records)
    make(128, records)
    make(260, records)
    args = make(261, records)
    return args, records, calls


def test_chain_binds_every_prior_request(chain):
    args, records, calls = chain
    calls.clear()
    assert review.validate_prefixes(**args) == records[-1]["evidence"]
    assert calls == [(120, 8834, 128), (128, 8834, 260), (260, 8834, 261)]


@pytest.mark.parametrize(
    "change",
    [
        "gate",
        "clock",
        "cursor",
        "hidden",
        "reordered",
        "dev",
        "log",
        "chain",
        "repeat",
        "profile",
        "restart",
    ],
)
def test_reject_changed_evidence(chain, change, monkeypatch):
    a, _, _ = chain
    last = a["archive"]["past"][-1]
    if change == "gate":
        a["prefixes"][128] = review.digest("different positive gate")
    elif change == "clock":
        last["update_hours"] = a["credit"]
    elif change == "cursor":
        last["cursor"] = review.digest("another")
    elif change == "hidden":
        a["archive"]["past"].pop(1)
    elif change == "reordered":
        a["archive"]["past"].reverse()
    elif change == "dev":
        write(a["out"] / "dev-120.json", dict(causal=2.0))
    elif change == "log":
        a["rows"][8]["objective"] = 2.2
    elif change == "chain":
        last["evidence"] = review.digest("tampered")
    elif change == "repeat":
        last["step"] = 128
    elif change == "profile":
        last["profile"] = review.digest("wrong profile")
    elif change == "restart":
        monkeypatch.setattr(
            state_trace, "verify", lambda *args, **kwargs: review.digest("new")
        )
    with pytest.raises(ValueError):
        review.validate_prefixes(**a)
