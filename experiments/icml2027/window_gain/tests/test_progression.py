import copy
import math

import pytest

from window_gain import STRATA
from window_gain.progression import positions, review, text


def reference():
    short, long = (
        dict(nll=x, first=5.0, accuracy=0.25, first_accuracy=0.0625, background=3.0)
        for x in (4.0, 3.75)
    )

    def metric(row):
        return dict(
            **row,
            bits_per_byte=row["nll"] / math.log(2),
            perplexity=math.exp(row["nll"]),
        )

    metrics = dict(short=metric(short), long=metric(long), short_minus_full_nll=0.25)
    return dict(
        protocol=1,
        panel=2,
        decoder=3,
        region_metric=4,
        tokenizer=5,
        split="development",
        span=65536,
        world=8,
        trials=[],
        constructed=[],
        retrieve=False,
        rows=[
            dict(
                short=short.copy(),
                long=long.copy(),
                domain=d,
                id=i,
                span=16384,
                bytes=256,
                tokens=256,
                source=f"{64*j+i:064x}",
                suffix=f"{64*j+i+256:064x}",
            )
            for j, d in enumerate(STRATA)
            for i in range(64)
        ],
        causal=long["nll"],
        first=long["first"],
        metrics=metrics,
        domains={d: copy.deepcopy(metrics) for d in STRATA},
    )


def test_ordinary_stays_capped():
    anchor = reference()
    text(copy.deepcopy(anchor), anchor)
    assert positions(9088) == 4897629184
    assert positions(10882) == 6778774528


@pytest.mark.parametrize("step", [8954, 9089, 10882, True])
def test_step_restricted(step, tmp_path):
    with pytest.raises(ValueError, match="mid-stage"):
        review(tmp_path, step)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda x: x.update(retrieve=True),
        lambda x: x.update(span=16384),
        lambda x: x.update(split="other"),
        lambda x: x["rows"][9].update(source="0" * 64),
        lambda x: x["rows"][-1].update(span=65536),
        lambda x: x["rows"][2]["short"].update(first=float("nan")),
        lambda x: x["domains"][STRATA[0]]["long"].update(perplexity=4.2),
        lambda x: x["metrics"]["short"].update(bits_per_byte=42.0),
        lambda x: x["metrics"].update(short_minus_full_nll=-0.25),
        lambda x: x.update(causal=4.0),
    ],
)
def test_ordinary_rejects_drift(mutate):
    a = reference()
    b = copy.deepcopy(a)
    mutate(b)
    with pytest.raises(ValueError):
        text(b, a)
