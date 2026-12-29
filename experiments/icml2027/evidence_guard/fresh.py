"""Paired fresh evaluations. Only clean IDs and page chronology reach the frozen reader."""

import numpy as np
import torch

from .fixtures import REUSE, SEEDS, ROWS, samples
from .gate import RULES, active, decide, require, veto

DRAWS = 10000
BOOT_SEED = 702651


def _same(a, b):
    return all(torch.equal(x, y) for x, y in zip(a, b, strict=True))


def _read(net, pair, slots, no_age):
    prediction = net(pair, no_age=no_age)
    raw = prediction.top(pair)[:, slots]
    reversed_pair = pair.reverse()
    reversed_ids = net(reversed_pair, no_age=no_age).top(reversed_pair)[:, slots]
    result = {"raw": raw}
    for mode in RULES:
        gated, outcome = veto(pair, prediction, slots, mode)
        ids = gated.top(pair)[:, slots]
        require(
            torch.equal(ids, torch.where(outcome.accepted[:, None], raw, -1)),
            "veto changed a retained proposal",
        )
        result[mode] = ids
    return result, (reversed_ids != raw).any(1)


def _data(ids, gold, stale):
    valid = (gold >= 0).all(1)
    require(
        ((gold == -1).all(1) | valid).all() and ids.shape == gold.shape == stale.shape,
        "incorrect synthetic target shape",
    )
    full = (ids >= 0).all(1)
    exact = full & valid & (ids == gold).all(1)
    abstain = (ids < 0).all(1)
    return dict(
        correct=exact,
        wrong=full & ~exact,
        abstain=abstain,
        partial=~full & ~abstain,
        stale=full & (stale >= 0).all(1) & (ids == stale).all(1),
    )


def _totals(stats):
    counts = {k: int(v.sum()) for k, v in stats.items()}
    require(
        sum(counts[k] for k in ("correct", "wrong", "partial", "abstain")) == len(stats["correct"]),
        "address classification is incomplete",
    )
    return counts


def _effect(a, b, draws):
    delta = (a.to(torch.int8) - b.to(torch.int8)).numpy()
    assert delta.shape == (draws.shape[1],)
    if not delta.any():
        return dict(delta=0.0, ci95=[0.0, 0.0])
    means = np.einsum("ij,j->i", draws, delta, dtype=np.int64) / len(delta)
    return dict(delta=float(delta.mean()), ci95=np.quantile(means, [0.025, 0.975]).tolist())


def _summary(outputs, permutations, cases, draws):
    report = {}
    stats = {}
    for name, arms in outputs.items():
        _, gold, stale = cases[name]
        rows = {k: _data(ids, gold, stale) for k, ids in arms.items()}
        stats[name] = rows
        direct = rows["complete"]
        primary = rows["majority"]
        for k in ("correct", "wrong"):
            require(not (primary[k] & ~direct[k]).any(), "veto introduced an address")
        report[name] = dict(
            cases=len(gold),
            answerable=int((gold >= 0).all(1).sum()),
            reversed_raw_changes=int(permutations[name].sum()),
            rules={k: _totals(v) for k, v in rows.items()},
            majority_minus_complete={
                k: _effect(primary[k], direct[k], draws) for k in ("correct", "wrong")
            },
        )
    twins = {}
    for count in REUSE:
        a, b = "valid_shared_" + str(count), "missing_shared_" + str(count)
        require(_same(cases[a].pair, cases[b].pair), "changed twin input")
        require((cases[a].gold >= 0).all() and (cases[b].gold == -1).all(), "invalid twin targets")
        actual = decide(cases[a].pair.visible, cases[a].gold)
        require((actual.visible_count == count).all(), "changed overlap design")
        informative = stats[a]["raw"]["correct"]
        paired = {}
        for mode in RULES:
            require(torch.equal(outputs[a][mode], outputs[b][mode]), "twin decisions differ")
            won = stats[a][mode]["correct"]
            lost = stats[b][mode]["wrong"]
            require(torch.equal(won, lost & informative), "unpaired contradictory score")
            paired[mode] = dict(
                valid_kept=int(won.sum()), missing_accepted=int((lost & informative).sum())
            )
        twins[str(count)] = dict(informative=int(informative.sum()), rules=paired)
    interventions = {}
    for source in ("indirect", "revision", "stale_first"):
        other = source + "_swap_age"
        left, right = cases[source], cases[other]
        require(
            _same(left.pair[:2], right.pair[:2])
            and torch.equal(left.pair.positions.flip(1), right.pair.positions),
            "invalid chronology intervention",
        )
        require(
            torch.equal(right.gold, left.gold if source == "indirect" else left.stale),
            "age-specific label mismatch",
        )
        interventions[source] = {}
        for key in ("raw", "majority"):
            both = stats[source][key]["correct"] & stats[other][key]["correct"]
            changed = (outputs[source][key] != outputs[other][key]).any(1)
            interventions[source][key] = dict(
                both_correct=int(both.sum()), changed=int(changed.sum())
            )
    return dict(conditions=report, same_input=twins, chronology=interventions)


@torch.inference_mode()
def measure(net):
    require(torch.get_num_threads() == 1, "one CPU thread required")
    slots = active(net)
    groups = [samples(s) for s in SEEDS]
    n = len(groups) * ROWS
    rng = np.random.default_rng(BOOT_SEED)
    draws = rng.multinomial(n, np.full(n, 1 / n), size=DRAWS).astype(np.int16)
    observations = {}
    for name, case in groups[0].items():
        blocks = [group[name] for group in groups]
        pair = type(case.pair)(*(torch.cat(x) for x in zip(*(b.pair for b in blocks), strict=True)))
        observations[name] = type(case)(
            pair, torch.cat([b.gold for b in blocks]), torch.cat([b.stale for b in blocks])
        )
    report = dict(
        seeds=list(SEEDS),
        rows_per_seed=ROWS,
        addresses_per_cell=n,
        bootstrap=dict(draws=DRAWS, seed=BOOT_SEED, unit="row within a condition", pointwise=True),
    )
    for name, no_age in (("reader", False), ("reader_without_age", True)):
        decoded = {}
        reversed_changes = {}
        for condition, trial in observations.items():
            decoded[condition], reversed_changes[condition] = _read(net, trial.pair, slots, no_age)
        out = _summary(decoded, reversed_changes, observations, draws)
        if no_age:
            require(
                all(v["changed"] == 0 for x in out["chronology"].values() for v in x.values()),
                "age suppression changed the output under chronology swap",
            )
        report[name] = out
    return report
