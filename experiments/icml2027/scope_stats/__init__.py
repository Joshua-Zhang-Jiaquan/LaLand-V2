"""Aggregate schema for the registered two-pointer comparison on 36 pairs.

`current` and optional `previous` contain `effects`, `addresses`, `rounding`
and `criteria`. Effects are grouped by all, first and later slots. Each
estimate reports mean, ci95 and by_domain (en and math). Losses are nats.
Within each view, *_gain is comparator loss minus mixed loss. Complete
uses the archived short and FP64 global probabilities. Complete_fp32 uses
the archived short and deployed FP32 global inputs. *_identity measures
donated minus original. *_rounding measures deployed minus FP64 global.

Addresses report counts and signed changes on affected blocks. Positive
and negative contributions use the entire stage denominator. An empty
conditional mean is None. Direction counts use [positive, zero, negative].
With two endpoints, `change` uses current minus previous before resampling.
Its address mask is the union over time. Transitions report mask changes.
The caller binds checkpoint identity. Only the 11,394 criteria apply
to the primary endpoint. Earlier criteria remain descriptive.
"""

import math

import numpy as np

from source_131_verify.estimates import require, table

VIEWS = ("original", "donated")
STAGES = {"all": slice(None), "first": slice(1), "later": slice(1, None)}


def _mix(a, b):
    # -log((exp(-a)+exp(-b))/2), including exact equality and rare labels.
    return np.minimum(a, b) - np.log1p(0.5 * np.expm1(-np.abs(a - b)))


def _directions(values):
    return [int((values > 0).sum()), int((values == 0).sum()), int((values < 0).sum())]


def _close(x, y):
    require(math.isclose(x, y, abs_tol=2e-12, rel_tol=1e-12), "unreconciled contribution")


def _part(x, mask, mean):
    # x contains signed per-token gains. An address is fixed for all 32 slots.
    active = x[mask]
    pos = float(active[active > 0].sum() / x.size)
    neg = float(active[active < 0].sum() / x.size)
    rest = float(x[~mask].sum() / x.size)
    _close(pos + neg + rest, mean)
    blocks = active.mean(-1)
    win = float(blocks[blocks > 0].sum() / mask.size)
    loss = float(blocks[blocks < 0].sum() / mask.size)
    _close(win + loss + rest, mean)
    return dict(
        changed_mean=float(active.mean()) if active.size else None,
        positive=pos,
        negative=neg,
        unchanged=rest,
        changed_tokens=_directions(active),
        changed_blocks=_directions(blocks),
        block_positive=win,
        block_negative=loss,
        all_pairs=_directions(x.mean((-2, -1)).mean(-1)),
    )


def _report(values, changed):
    effects = table(values)
    for k in values:
        _close(
            effects["all"][k]["mean"],
            (effects["first"][k]["mean"] + 31 * effects["later"][k]["mean"]) / 32,
        )
    addresses = {}
    for i, name in enumerate(VIEWS):
        mask = changed[:, :, i]
        groups = {}
        for stage, slots in STAGES.items():
            row = {
                "targets": int(mask.size * values["short"][..., slots].shape[-1]),
                "affected_targets": int(mask.sum() * values["short"][..., slots].shape[-1]),
            }
            for control in ("global", "restricted", "short", "complete"):
                key = f"{name}_{control}_gain"
                row[control] = _part(values[key][..., slots], mask, effects[stage][key]["mean"])
            groups[stage] = row
        addresses[name] = dict(
            changed_blocks=int(mask.sum()),
            total_blocks=mask.size,
            recipients=int(mask.any(2).sum()),
            pairs=int(mask.any((1, 2)).sum()),
            slots=groups,
        )
    return dict(effects=effects, addresses=addresses)


def _endpoint(raw, short, changed):
    for x, shape in ((raw, (36, 2, 2, 4, 8, 32)), (short, (36, 2, 8, 32))):
        require(
            isinstance(x, np.ndarray)
            and x.shape == shape
            and x.dtype == np.float64
            and np.isfinite(x).all()
            and (x >= 0).all(),
            "expected finite FP64 NLLs",
        )
    require(
        isinstance(changed, np.ndarray)
        and changed.shape == (36, 2, 2, 8)
        and changed.dtype == np.bool_,
        "expected ordered-pair change flags",
    )
    values = {"short": short}
    rounding = {}
    for i, name in enumerate(VIEWS):
        native, restricted, deployed, disabled = np.moveaxis(raw[:, :, i], 2, 0)
        keep = ~changed[:, :, i]
        require(np.array_equal(native[keep], restricted[keep]), "unchanged pair changed likelihood")
        mixed = _mix(native, restricted)
        losses = {
            "global": native,
            "restricted": restricted,
            "mixed": mixed,
            "deployed": deployed,
            "disabled": disabled,
            "complete": _mix(short, native),
            "complete_fp32": _mix(short, deployed),
        }
        values.update({name + "_" + k: v for k, v in losses.items()})
        for k in ("global", "restricted", "short", "complete", "complete_fp32", "deployed"):
            base = short if k == "short" else losses[k]
            values[f"{name}_{k}_gain"] = base - mixed
        delta = deployed - native
        values[name + "_rounding"] = delta
        rounding[name] = dict(
            count=int(np.count_nonzero(delta)),
            max_abs=float(np.max(np.abs(delta))),
            mean_abs=float(np.mean(np.abs(delta))),
        )
    for k in ("global", "restricted", "mixed", "complete"):
        values[k + "_identity"] = values["donated_" + k] - values["original_" + k]
    result = _report(values, changed)
    gates = {
        k: result["effects"]["all"][k]["ci95"][0] > 0
        for k in (
            "original_global_gain",
            "original_restricted_gain",
            "original_short_gain",
            "mixed_identity",
        )
    }
    gates["mixing"] = gates["original_global_gain"] and gates["original_restricted_gain"]
    gates["extension"] = gates["original_short_gain"] and gates["mixed_identity"]
    gates["joint"] = gates["mixing"] and gates["extension"]
    return dict(**result, rounding=rounding, criteria=gates), values


def summarize(raw, short, changed, previous=None):
    """Use shared draws within domains, with the three English pairs first.

    Raw axes are pair, direction, original/donated, channel, block and slot.
    Channels are global, restricted, deployed and pointer-disabled, in order.
    Short scores omit the view and channel axes. Changed flags omit channel
    and slot. Both score arrays contain FP64 NLL values, including archived
    FP32 terms promoted by the caller. The caller authenticates those terms.
    """
    current, values = _endpoint(raw, short, changed)
    result = dict(
        current=current,
        pairs=36,
        recipients=72,
        targets_per_view=18432,
        pair_counts={"en": 3, "math": 33},
        seed=42,
        draws=10000,
        directions=["positive", "zero", "negative"],
    )
    if previous is not None:
        require(type(previous) is tuple and len(previous) == 3, "expected prior endpoint tuple")
        old, before = _endpoint(*previous)
        prior = previous[2]
        delta = _report({k: values[k] - before[k] for k in values}, changed | prior)
        transitions = {}
        for i, name in enumerate(VIEWS):
            a, b = prior[:, :, i], changed[:, :, i]
            transitions[name] = dict(
                both=int((a & b).sum()),
                neither=int((~a & ~b).sum()),
                previous_only=int((a & ~b).sum()),
                current_only=int((b & ~a).sum()),
            )
        result.update(previous=old, change=dict(**delta, transitions=transitions))
    return result
