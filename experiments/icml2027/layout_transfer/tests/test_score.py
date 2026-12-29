"""Independent contract checks, including the distinction between initial and decoded first."""

from dataclasses import replace
import numpy as np
import pytest

from layout_transfer import panel as p, Readout, evaluate
from layout_transfer.score import _measure, _validate
from layout_transfer.summary import _interval


@pytest.fixture(scope="module")
def synthetic():
    x, y = next((x, y) for x, y in p._family(1) if y.condition == "direct")
    pages = np.array([[y.required[0], -1]], dtype=np.int64)
    return x[None, :], y, Readout(pages, np.array([y.answer], dtype=np.int64))


def test_independent_initial_and_generated_first(synthetic):
    x, y, r = synthetic
    wrong = int(x[0, -1])
    generated = r.address.copy()
    published = _validate(replace(r, initial=np.array([wrong]), generated=generated), x)
    scores = _measure(y, published, 0)
    assert scores["initial_top1"] == 0
    assert scores["generated_exact"] == scores["first_changed"] == scores["generated_first"] == 1
    generated[0, 0] = wrong
    scores = _measure(
        y, _validate(replace(r, initial=np.array([y.answer[0]]), generated=generated), x), 0
    )
    assert scores["initial_top1"] == scores["first_changed"] == scores["address_exact"] == 1
    assert scores["generated_exact"] == scores["generated_first"] == 0


@pytest.mark.parametrize(
    "case",
    [
        "recent",
        "future",
        "repeat",
        "wrong_type",
        "width",
        "not_supported",
        "bad_keep",
        "absent_page",
        "initial_only",
        "generated_only",
        "masked",
        "special_id",
        "floating",
        "multibatch",
        "negative",
    ],
)
def test_invalid_prediction(case, synthetic):
    x, y, r = synthetic
    wrong = int(x[0, -1])
    bad = {
        "recent": replace(r, pages=np.array([[p.WIDTH // 16 - 1, -1]])),
        "future": replace(r, pages=np.array([[p.WIDTH // 16, -1]])),
        "repeat": replace(r, pages=np.array([[y.required[0]] * 2])),
        "wrong_type": replace(r, pages=r.pages.astype(float)),
        "width": replace(r, address=r.address[:, :3]),
        "not_supported": replace(r, address=np.array([[wrong] * 4])),
        "bad_keep": replace(r, used=np.zeros((1, 2), dtype=bool)),
        "absent_page": replace(r, used=np.ones((1, 2), dtype=bool)),
        "initial_only": replace(r, initial=r.address[:, 0]),
        "generated_only": replace(r, generated=r.address),
        "masked": replace(r, initial=np.array([-1]), generated=r.address),
        "special_id": replace(r, initial=r.address[:, 0], generated=np.full((1, 4), p.VOCAB)),
        "floating": replace(r, address=r.address.astype(float)),
        "multibatch": replace(r, address=np.tile(r.address, (2, 1))),
        "negative": replace(r, address=np.full((1, 4), -2)),
    }[case]
    with pytest.raises(ValueError):
        _validate(bad, x)


def test_full_callback_sees_only_immutable_prefixes_and_no_hidden_oracle():
    calls = []

    def callback(prefix):
        assert not prefix.flags.writeable and prefix.dtype == np.dtype("<i4")
        assert prefix.shape[1] == p.WIDTH and len(prefix) <= 14
        with pytest.raises(ValueError):
            prefix.setflags(write=True)
        calls.append(len(prefix))
        pages = np.full((len(prefix), 2), -1, dtype=np.int64)
        abstain = np.full((len(prefix), 4), -1, dtype=np.int64)
        return dict(
            skip=Readout(pages, abstain),
            decoder=Readout(pages, abstain, initial=prefix[:, -1], generated=prefix[:, -5:-1]),
        )

    result = evaluate(callback, baseline="skip", batch=14)
    assert sum(calls) == 5040
    a = result["methods"]["skip"]
    b = result["methods"]["decoder"]
    assert a["generation"] is False and b["generation"] is True
    assert "generated_first" not in a["conditions"]["direct"]["counts"]
    assert a["conditions"]["missing"]["counts"]["abstain"] == 720
    assert b["conditions"]["direct"]["counts"]["first_changed"] == 720
    assert b["conditions"]["direct"]["generated_first_minus_initial_top1"]["delta"] == 0.0
    assert b["conditions"]["indirect"]["generation_given_correct_address"] is None
    assert "generated_exact" not in b["versus_baseline"]["rival"]


def test_changed_reader_roster_rejected():
    count = 0

    def callback(prefix):
        nonlocal count
        count += 1
        r = Readout(np.full((len(prefix), 2), -1), np.full((len(prefix), 4), -1))
        return dict(first=r) if count == 1 else dict(first=r, other=r)

    with pytest.raises(ValueError, match="method panel"):
        evaluate(callback, baseline="first")
    assert count == 2


def test_draws_use_families_only():
    x = np.zeros((16, 5, 9))
    x[:8] = 1
    rng = np.random.default_rng(2027)
    weights = rng.multinomial(16, np.full(16, 1 / 16), size=10000) / 16
    assert _interval(x, weights) == _interval(x[:, :1, :1], weights)
    assert _interval(x, weights) == dict(delta=0.5, ci95=[0.25, 0.75])


@pytest.mark.parametrize("size", [0, True, 33])
def test_invalid_batch(size):
    with pytest.raises(ValueError):
        evaluate(None, baseline="bad", batch=size)
