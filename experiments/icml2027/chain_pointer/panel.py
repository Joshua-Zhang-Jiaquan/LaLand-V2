"""Paired synthetic interventions. Each trial shares the original selected pair."""

import torch
from .fixtures import Cases, batch
from .reader import Prediction, likelihood


def identical(a, b):
    return all(torch.equal(x, y) for x, y in zip(a, b, strict=True))


def cases(seed, rows):
    def fresh(kind, group, **kwargs):
        return batch(seed + group, kind, rows=rows, layout="unseen", high=True, **kwargs)

    streams = {
        "seen": batch(seed, "direct", rows=rows),
        "direct": fresh("direct", 1),
        "near": fresh("near", 2),
        "alternate": fresh("near", 2, switch=True),
        "update": fresh("update", 3),
        "chain": fresh("chain", 4),
        "payload": fresh("chain", 4, switch=True),
        "chain_decoy": fresh("chain_decoy", 5),
        "query_link_overlap": fresh("overlap", 6),
        "duplicate_payload": fresh("repeated", 7),
        "small_alphabet": fresh("chain", 8, vocabulary=32),
        "dual": fresh("dual", 9),
        "dual_alt": fresh("dual", 9, switch=True),
        "dual_near": fresh("dual_near", 10),
        "dual_near_alt": fresh("dual_near", 10, switch=True),
        "missing": fresh("missing", 11),
        "missing_near": fresh("missing_near", 12),
        "missing_link": fresh("chain_missing", 13),
        "unseen_lengths": fresh("unseen_lengths", 14),
        "gap": fresh("gap", 15),
        "reversed_fields": fresh("different_order", 16),
        "ambiguous_chain": fresh("ambiguous_chain", 17),
        "ambiguous_direct": fresh("ambiguous_direct", 17),
        "longer_reply": fresh("chain", 18, width=6),
        **{f"shift_{i}": fresh("legacy", 19, shift=i) for i in range(5)},
    }
    update = streams["update"]
    streams["age_flip"] = Cases(
        update.pair._replace(positions=update.pair.positions.flip(1)), update.stale, update.gold
    )
    for name, alt in (("near", "alternate"), ("dual", "dual_alt"), ("dual_near", "dual_near_alt")):
        a, b = streams[name], streams[alt]
        assert identical(a.pair[1:], b.pair[1:])
        assert (a.gold != b.gold).all()
        if name != "dual":
            assert ((a.pair.visible != b.pair.visible).sum(-1) == 1).all()
    assert identical(streams["ambiguous_chain"].pair, streams["ambiguous_direct"].pair)
    assert (streams["ambiguous_chain"].gold != streams["ambiguous_direct"].gold).all()
    for i in range(1, 5):
        a, b = streams["shift_0"], streams[f"shift_{i}"]
        assert identical(a.pair[1:], b.pair[1:])
        assert torch.equal(a.pair.visible.roll(-i, -1), b.pair.visible)
    a, b = streams["chain"], streams["payload"]
    assert torch.equal(a.pair.visible, b.pair.visible)
    assert torch.equal(a.pair.positions, b.pair.positions)
    assert ((a.pair.tokens != b.pair.tokens).sum((1, 2)) == 4).all()
    return streams


def read(model, pair, opts):
    if getattr(model, "kernel", None) is not None and not isinstance(
        model.kernel, torch.nn.Parameter
    ):
        # Reuse the original frozen readout, including its own tie policy.
        result = model(pair.visible, pair.tokens, pair.valid)
        return result.top()[0], Prediction(result.log_pointer.exp() * result.informative[..., None])
    pred = model(pair, **opts)
    return pred.top(pair), pred


@torch.no_grad()
def evaluate(model, streams, **opts):
    model.eval()
    outcomes = {}
    report = {}
    max_drift = 0.0
    for name, sample in streams.items():
        pair, gold, stale = sample
        width = gold.size(1)
        predicted, p = read(model, pair, opts)
        reverse, other = read(model, pair.reverse(), opts)
        restored = other.address.unflatten(-1, (2, 16)).flip(-2).flatten(-2)
        drift = float((restored - p.address).abs().max())
        max_drift = max(drift, max_drift)
        assert p.address.isfinite().all() and (p.address >= 0).all()
        assert (p.address.sum(-1) <= 1.000001).all()
        assert (p.address * (~pair.valid.flatten(1)[:, None])).count_nonzero() == 0
        hits = predicted[:, :width] == gold
        exact = hits.all(-1)
        rev = (reverse[:, :width] == gold).all(-1)
        unsupported = predicted[:, width:] >= 0
        score = likelihood(p, pair, gold)
        stats = dict(
            exact=int(exact.sum()),
            first=int(hits[:, 0].sum()),
            correct_tokens=int(hits.sum()),
            labels=gold.numel(),
            fallback_all=int((predicted[:, :width] < 0).all(-1).sum()),
            spill=int(unsupported.any(-1).sum()),
            reverse_changes=int((reverse != predicted).any(-1).sum()),
            nll_floor_1e_12=round(float(-score.clamp_min(1e-12).log().mean()), 6),
        )
        if (stale >= 0).all():
            stats["stale"] = int((predicted[:, :width] == stale).all(-1).sum())
        report[name] = stats
        outcomes[name] = exact & rev
    pairs = {}
    for left, right in (
        ("near", "alternate"),
        ("chain", "payload"),
        ("dual", "dual_alt"),
        ("dual_near", "dual_near_alt"),
        ("update", "age_flip"),
        ("ambiguous_chain", "ambiguous_direct"),
    ):
        both = outcomes[left] & outcomes[right]
        pairs[left] = int(both.sum())
    pairs["all_shifts"] = int(torch.stack([outcomes[f"shift_{i}"] for i in range(5)]).all(0).sum())
    assert pairs["ambiguous_chain"] == 0
    return dict(cases=report, paired_exact=pairs, reverse_max_abs=max_drift)
