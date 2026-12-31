"""No training IDs, weights or accelerator needed."""

from copy import deepcopy
import math
import numpy as np
import pytest
from dual_greedy import Emission, Projection, Step
from incremental_time import (
    audit,
    check_unit,
    prior,
    summarize,
    expand,
    CACHED,
    ORDERS,
    VIEWS,
    CONFIG,
    digest,
)


def example(odds=-2, target=2, logits=(0, 1, 0, -2), postings=((2, 1, 4),)):
    e = Emission(
        np.asarray(logits, dtype=np.float32),
        (2, 2, 0),
        (True, True, False),
        (math.log(0.2), math.log(0.8), -math.inf),
        math.log(0.5),
        math.log(0.5),
    )
    proj = Projection(e, 4, postings, odds)
    return (
        e,
        Step(
            0,
            target,
            proj.greedy(),
            proj.scores(target),
            odds,
            len(proj.candidates),
            bool(postings),
        ),
        postings,
    )


@pytest.mark.parametrize("odds", (-1e4, 0.0, 1e4))
def test_independent_probabilities_and_order(odds):
    for postings in ((), ((2, 1, 4),), ((9, 1, 4), (7, 2, 4), (4, 2, 4))):
        e, r, p = example(odds=odds, postings=postings)
        base, final = audit.distribution(e, r, p)
        assert np.isclose(final.sum(), 1)
        assert np.isclose(base.sum(), 1)
        assert np.isclose(base[2], 0.5 + 0.5 / (2 + math.e + math.exp(-2)))
        with pytest.raises(ValueError):
            audit.distribution(
                e,
                r.__class__(
                    0, 0, r.greedy, r.nll, r.prior_log_odds, r.candidates, r.lexical
                ),
                p,
            )
        a = audit.compare([(e, r, p)], [(e, r, p)])
        assert (
            a["max_probability_delta"] == 0
            and a["max_logit"] == 0
            and a["different_logits"] == 0
        )
        b = audit.compare(
            [(e, r, p)], [example(odds=odds, postings=postings, logits=(1, 1, 0, -1))]
        )
        assert (
            b["max_logit"] == 1 and b["max_base_tv"] > 0 and b["different_logits"] == 1
        )


def test_clean():
    x, y = audit.clean()
    assert (
        digest([x, y])
        == "bd360fa79e4908f3d6fb9a33c9c16da10afcec94c7e0afa2849914c40d255414"
    )
    with pytest.raises(ValueError):
        audit.compare([example()], [example(postings=())])


def fake():
    p = prior()
    seen = {}
    for k, name in VIEWS.items():
        w, n = CONFIG[name]
        counts = dict(
            layers=28,
            queries_per_block=n,
            lexical_prefix=130816,
            neural_prefix=w,
            body_positions_per_layer=64 if k in CACHED else 2048,
            pointer_positions=2048,
            vocab_positions=64,
            commits=2,
            blocks=2,
            accepted=64,
            block_kv_bytes=0,
            block_kv_peak_bytes=1132544 if k in CACHED else 0,
        )
        seen[k] = dict(observed=p[name].copy(), work=counts)
    events = [
        [
            dict(
                path=k,
                witness=digest(seen[k]),
                wall=[2, 1, 2],
                cpu=[1, 1, 1 if k in CACHED else 4],
            )
            for k in o
        ]
        for o in ORDERS
    ]
    return p, seen, events


def test_timing_and_matching():
    p, seen, events = fake()
    result = summarize(seen, events, p)
    assert result["cpu"]["ratios"]["CD"]["total"]["values"] == [2] * 4
    assert result["wall"]["ratios"]["AB"]["prefill"]["median"] == 1.0
    bad = deepcopy(events)
    bad[0][0]["witness"] = bad[0][1]["witness"]
    for mutation in (events[1:], events[::-1], bad):
        with pytest.raises(ValueError):
            summarize(seen, mutation, p)
    for bad in ([1, True, 2], [0, 3, 3], [1, 1], [1, 2, -4]):
        with pytest.raises(ValueError):
            expand(bad)


def test_every_warmup_work_count():
    p, seen, _ = fake()
    for k in seen:
        for metric in seen[k]["work"]:
            bad = deepcopy(seen[k])
            bad["work"][metric] += 1
            with pytest.raises(ValueError):
                check_unit(k, bad, p)
    seen["C"]["observed"]["signature"] = "0" * 64
    with pytest.raises(ValueError):
        check_unit("C", seen["C"], p)


def test_real_scratch_storage():
    import torch
    from incremental_time.run import audit_scratch

    def allocate():
        return torch.empty((1, 1, 2, 79, 64), dtype=torch.bfloat16)

    kv = [(allocate(), allocate()) for _ in range(28)]
    meter = dict(block_kv_bytes=1132544)
    audit_scratch(kv, meter)
    for bad in (kv[0][1], kv[0][0].float(), kv[1][0], allocate()[..., :-1]):
        with pytest.raises(ValueError, match="invalid BF16"):
            audit_scratch([(bad, kv[0][1]), *kv[1:]], meter)
    with pytest.raises(ValueError, match="invalid BF16"):
        audit_scratch(kv, dict(block_kv_bytes=2265088))
