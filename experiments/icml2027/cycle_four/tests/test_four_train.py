"""Check stage admission and cross-width review with synthetic receipts."""

from unittest.mock import patch

import pytest

from cycle_four import campaign, replay, train
from data import save
from evaluation.long_context import digest
from training import train as base


@pytest.mark.parametrize(
    "step,stop",
    [
        (120, 8834),
        (8833, 8834),
        (8834, 8954),
        (8850, 8954),
        (8954, 10882),
        (10882, 11002),
        (11770, 11778),
    ],
)
def test_preflight(tmp_path, step, stop):
    recipe = campaign.Recipe(**campaign.design("H2", stop))
    rid = recipe.id
    out = tmp_path / rid
    out.mkdir()
    source = campaign.identity("research")
    base_meta = dict(
        seed=42, world=8, source=source, recipe=recipe.fixed(), release_sha256="f" * 64
    )
    cursor = dict(step=step, file=f"step-{step:06d}.pt", sha256="1" * 64)
    save(out / "latest.json", cursor)
    save(out / "run.json", base_meta)
    record = dict(**base_meta, step=step, tokens=replay.TOKENS[step], sha256=cursor["sha256"])
    save(out / f"step-{step:06d}.json", record)
    milestone = replay.last_milestone(step)
    prior = dict(promotion=True, span=base.STEPS[milestone - 1][1])
    save(out / f"dev-{milestone}.json", prior)
    anchor = dict(span=16384)
    review = dict(
        version=campaign.VERSION,
        source=source,
        panel=train.layout.PANEL,
        cases="2" * 64,
        suffixes="3" * 64,
        recipes={rid: digest(recipe.__dict__)},
        attempts={rid: "002"},
        release=base_meta["release_sha256"],
        cursors={rid: digest(cursor)},
        scores={rid: digest(prior)},
        canonical={rid: digest(anchor)},
        profiles={rid: digest({"width": 16384})},
    )
    with (
        patch.object(train, "profile", return_value={"width": 16384}),
        patch.object(train.layout, "cases", return_value=review["cases"]),
        patch.object(train.layout, "summary") as fresh,
        patch.object(train.long_eval, "_checked") as longer,
        patch.object(train.long_eval, "references", return_value=[anchor]) as refs,
    ):
        train.preflight(recipe, tmp_path, review)
        assert fresh.called == (milestone <= 8834)
        assert longer.called == (milestone > 8834)
        if step >= 8834:
            refs.assert_called_once_with(out, base.STEPS[step][0])
            review["canonical"][rid] = "0" * 64
            with pytest.raises(ValueError, match="reference"):
                train.preflight(recipe, tmp_path, review)
        else:
            refs.assert_not_called()
        save(out / f"step-{step:06d}.json", dict(record, tokens=record["tokens"] + 1))
        with pytest.raises(ValueError, match="restart"):
            train.preflight(recipe, tmp_path, review)


@pytest.mark.parametrize("stage", range(5))
def test_profile_width(tmp_path, stage):
    first = base.STARTS[stage]
    width = base.STEPS[first - 1][1]
    save(tmp_path / "latest.json", dict(step=first + 119))
    p = dict(warmup=20, measured=100, cost=dict(sample_step=first + 1))
    workers = [
        dict(rank=i, mass_audit=dict(coordinates=1, nonpositive=0, flagged=0, nonfinite=0))
        for i in range(8)
    ]
    path = tmp_path / f"execution-{width}.json"
    save(path, dict(workers=workers))
    with patch.object(train.audit, "profiles", return_value=dict(profiles=[p])) as profiles:
        assert train.profile(tmp_path) == p
        profiles.assert_called_once_with([tmp_path], width)
        workers[3]["mass_audit"]["nonfinite"] = 1
        save(path, dict(workers=workers))
        with pytest.raises(ValueError, match="memory audit"):
            train.profile(tmp_path)


def test_binding(tmp_path):
    recipe = campaign.Recipe(**campaign.design("F1", 120))
    run = train.runner()
    assert run.__wrapped__.__globals__["score"] is train.long_eval.score
    with patch.object(base.dist, "get_rank", side_effect=RuntimeError("no DDP")):
        with pytest.raises(RuntimeError, match="no DDP"):
            run(recipe, tmp_path, tmp_path, None, None)
    assert base.run.__globals__["score"] is base.score
    assert base.run.__globals__["restore"] is base.restore
