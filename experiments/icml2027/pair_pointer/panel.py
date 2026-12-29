"""Counterfactual selected-pair scoring, with the same clean IDs for all readers."""

import torch
from chain_pointer.fixtures import Cases
from chain_pointer.panel import cases as historical
from chain_pointer.reader import likelihood
from .fixtures import make


def first_only(pair):
    ids = pair.tokens.clone()
    positions = pair.positions.clone()
    ids[:, 1] = -1
    positions[:, 1] = -1
    return pair._replace(tokens=ids, positions=positions)


def paired(seed, rows):
    modes = (
        "direct",
        "tail",
        "separator",
        "near",
        "near_tail",
        "shared_value",
        "neighbor",
        "dominant",
        "competing",
        "nested",
        "competing_tail",
        "chain",
        "chain_tail",
        "partial_link",
        "cross_link",
        "update",
        "update_tail",
        "update_shift",
        "update_equal",
        "missing",
        "missing_link",
    )
    data = {key: make(seed + i, key, test=True, rows=rows) for i, key in enumerate(modes)}
    data["near_switch"] = make(
        seed + modes.index("near"), "near", test=True, rows=rows, change=True
    )
    for key in ("competing", "nested", "competing_tail"):
        other = make(seed + modes.index(key), key, test=True, rows=rows, prefer=0.5)
        assert torch.equal(other.gold, data[key].gold)
        assert torch.equal(other.pair.visible, data[key].pair.visible)
        assert torch.equal(
            other.pair.positions.sort(-1).values, data[key].pair.positions.sort(-1).values
        )
        data[key + "_balanced"] = other
    for key in ("update", "update_tail"):
        a = data[key]
        data[key + "_age_flip"] = Cases(
            a.pair._replace(positions=a.pair.positions.flip(1)), a.stale, a.gold
        )
    legacy = historical(seed + 1000, rows)
    for name in (
        "chain",
        "near",
        "small_alphabet",
        "chain_decoy",
        "dual",
        "dual_near",
        "dual_near_alt",
        "missing_near",
        "shift_1",
        "shift_4",
        "gap",
        "ambiguous_direct",
        "ambiguous_chain",
        "duplicate_payload",
        "reversed_fields",
        "query_link_overlap",
    ):
        data["prior_" + name] = legacy[name]
    assert ((data["near"].pair.visible != data["near_switch"].pair.visible).sum(-1) == 1).all()
    assert torch.equal(data["near"].pair.tokens, data["near_switch"].pair.tokens)
    return data


@torch.inference_mode()
def measure(model, data, *, first=False, **options):
    report = {}
    matched = {}
    for key, (pair, gold, stale) in data.items():

        def predict(p):
            x = first_only(p) if first else p
            out = model(x, **options)
            assert out.address.isfinite().all() and (out.address >= 0).all()
            assert (out.address.sum(-1) <= 1.000002).all()
            assert not out.address[:, gold.size(1) :].count_nonzero()
            return out.top(x)[:, : gold.size(1)], likelihood(out, x, gold)

        y, p = predict(pair)
        z, _ = predict(pair.reverse())
        correct = y == gold
        exact = correct.all(-1)
        swapped = (z == gold).all(-1)
        matched[key] = exact & swapped
        stats = dict(
            exact=int(exact.sum()),
            swapped=int(swapped.sum()),
            both=int(matched[key].sum()),
            changed=int((y != z).any(-1).sum()),
            correct_tokens=int(correct.sum()),
            fallback=int((y < 0).all(-1).sum()),
            nll=round(float(-p.clamp_min(1e-12).log().mean()), 6),
        )
        if (stale >= 0).all():
            stats["stale"] = int((y == stale).all(-1).sum())
        report[key] = stats
    pairs = {
        a: int((matched[a] & matched[b]).sum())
        for a, b in (
            ("near", "near_switch"),
            ("update", "update_age_flip"),
            ("update_tail", "update_tail_age_flip"),
            ("prior_dual_near", "prior_dual_near_alt"),
            ("prior_ambiguous_chain", "prior_ambiguous_direct"),
        )
    }
    assert pairs["prior_ambiguous_chain"] == 0
    return dict(cases=report, paired=pairs)
