"""Frozen four-path crossover scoring. Uses only NumPy and the synthetic transfer panel."""

import math
from typing import NamedTuple

import numpy as np

from relay_transfer import panel, score

MODES = ("actual", "intermediate", "fixed", "posterior")
CONTRASTS = tuple((new, old) for i, new in enumerate(MODES) for old in MODES[:i])
THRESHOLD = 0.9


class _Path(NamedTuple):
    ids: tuple
    probabilities: tuple


class _Trial(NamedTuple):
    address: tuple
    eligible: bool
    predictions: dict


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _freeze(record, modes=MODES):
    _check(
        type(record) is dict and set(record) == {"address", "eligible", "predictions"},
        "wrong record schema",
    )
    pair = score._numbers(record["address"], 2, panel.WIDTH // panel.PAGE - 1)
    active, predictions = record["eligible"], record["predictions"]
    _check(
        type(active) is bool and pair[0] != pair[1], "invalid eligibility or address"
    )
    _check(type(predictions) is dict and set(predictions) == set(modes), "wrong modes")
    paths = {}
    for mode in modes:
        entry = predictions[mode]
        _check(
            type(entry) is dict
            and set(entry) == {"ids", "confidence", "probabilities"},
            "wrong generation schema",
        )
        ids = score._numbers(entry["ids"], 4, panel.VOCAB)
        p = entry["probabilities"]
        _check(
            type(p) is list
            and len(p) == 4
            and all(
                type(v) is float
                and math.isfinite(v)
                and 1 - 1e-5 <= v * panel.VOCAB
                and v <= 1
                for v in p
            ),
            "invalid greedy emission probability",
        )
        _check(
            type(entry["confidence"]) is float and entry["confidence"] == p[0],
            "inconsistent first-token confidence",
        )
        paths[mode] = _Path(ids, tuple(p))
    fixed, posterior = paths["fixed"], paths["posterior"]
    _check(
        fixed.ids[0] == posterior.ids[0]
        and fixed.probabilities[0] == posterior.probabilities[0],
        "posterior changed slot zero",
    )
    if "commitment" in paths:
        u, v = paths["commitment"], paths["fixed_commitment"]
        _check(
            u.ids[0] == v.ids[0] and u.probabilities[0] == v.probabilities[0],
            "first commitment depended on later emissions",
        )
    _check(active or len(set(paths.values())) == 1, "veto changed an emission")
    return _Trial(pair, active, paths)


def _projection(trials, candidate):
    """Compare one candidate against actual via the unmodified three-column scorer.

    Duplicate the candidate into its mandatory spare column. Never interpret
    that duplicate as a reversal. All real contrasts are computed below.
    """

    def column(path):
        return dict(ids=list(path.ids), confidence=path.probabilities[0])

    rows = []
    for trial in trials:
        new = column(trial.predictions[candidate])
        rows.append(
            dict(
                address=list(trial.address),
                eligible=trial.eligible,
                predictions=dict(
                    actual=column(trial.predictions["actual"]),
                    intermediate=new,
                    reversed=new,
                ),
            )
        )
    return score.aggregate(rows)


def _join(views, *path):
    """Retain shared support counts and only the real columns from each projection."""
    entries = {}
    for mode, source in views.items():
        for key in path:
            source = source[key]
        entries[mode] = source
    first = entries["intermediate"]
    common = {k: v for k, v in first.items() if k not in ("methods", "effects")}
    methods = {"actual": first["methods"]["actual"]}
    for mode, entry in entries.items():
        _check(
            all(entry[k] == v for k, v in common.items())
            and entry["methods"]["actual"] == methods["actual"],
            "unmatched transfer projections",
        )
        methods[mode] = entry["methods"]["intermediate"]
    return dict(**common, methods=methods)


def _signals(rows, mode):
    paths = [trial.predictions[mode] for trial, _ in rows]
    p = np.array([item.probabilities for item in paths], dtype=np.float64)
    cols = dict(confidence=p[:, 0], high_confidence=p[:, 0] >= THRESHOLD)
    # Each row uses its own emitted sequence. There is no shared target here.
    for suffix, start in (("four", 0), ("continuation", 1)):
        n = 4 - start
        product = p[:, start:].prod(axis=1)
        cols[suffix + "_geometric_mean"] = product ** (1.0 / n)
        cols["high_" + suffix] = product >= THRESHOLD**n
    for role in score.ROLES:
        cols[role] = np.array(
            [
                trial.predictions[mode].ids == getattr(label, role)
                for trial, label in rows
            ]
        )
    if rows[0][1].answer:
        cols["exact"] = cols["payload"]
        cols["first"] = np.array(
            [trial.predictions[mode].ids[0] == label.answer[0] for trial, label in rows]
        )
    return cols


def pairs(signals):
    keys = tuple(signals)
    return tuple((u, v) for j, u in enumerate(keys) for v in keys[:j])


def _effects(signals, weights):
    return {
        f"{new}_minus_{old}": score._contrasts(signals[new], signals[old], weights)
        for new, old in pairs(signals)
    }


def _condition(views, name, signals, weights):
    out = _join(views, "conditions", name)
    n = out["queries"]
    for mode, cols in signals.items():
        entry = out["methods"][mode]
        _check(
            len(cols["confidence"]) == n
            and int(cols["high_confidence"].sum()) == entry["high_confidence"]
            and all(int(cols[k].sum()) == entry["commitments"][k] for k in score.ROLES),
            "inconsistent confidence or named continuations",
        )
        entry["commitment_rates"] = {k: v / n for k, v in entry["commitments"].items()}
        for suffix in ("four", "continuation"):
            avg, high = suffix + "_geometric_mean", "high_" + suffix
            entry[avg] = float(cols[avg].mean())
            entry[high] = int(cols[high].sum())
            entry[high + "_rate"] = entry[high] / n
        if name in panel.NEGATIVES:
            # Joint counts use the whole condition as denominator. Neither
            # choosing a payload nor rejecting one is an accuracy label.
            entry["confident_commitments"] = {
                high: {
                    role: int((cols[role] & cols[high]).sum()) for role in score.ROLES
                }
                for high in ("high_confidence", "high_four", "high_continuation")
            }
    out["effects"] = _effects(signals, weights)
    for name_of_method, view in views.items():
        expected = view["conditions"][name]["effects"]["intermediate_minus_actual"]
        actual = out["effects"][name_of_method + "_minus_actual"]
        _check(all(actual[k] == v for k, v in expected.items()), "condition mismatch")
    return out


def _primary(views, signals, weights):
    out = _join(views, "primary")
    success = {
        mode: v["exact"].reshape(panel.FAMILIES, 2, 2).all(axis=1)
        for mode, v in signals.items()
    }
    _check(
        out["key_pairs"] == 64
        and all(
            int(h.sum()) == out["methods"][m]["exact_both"] for m, h in success.items()
        ),
        "crossover reconciliation failed",
    )
    effects = {}
    for new, old in pairs(signals):
        change = score._change(success[new], success[old], weights)
        diff = success[new].sum(1) - success[old].sum(1)
        effect = dict(
            delta=change["delta"],
            ci95=change["ci95"],
            wins=change["increased"],
            losses=change["decreased"],
            families_improved=int((diff > 0).sum()),
            families_worse=int((diff < 0).sum()),
        )
        if old == "actual":
            _check(
                effect == views[new]["primary"]["effects"]["intermediate_minus_actual"],
                "paired family mismatch",
            )
        effects[f"{new}_minus_{old}"] = effect
    return dict(**out, effects=effects)


def _control(views, path, new, old, weights):
    out = _join(views, *path)
    for mode in new:
        changes = score._contrasts(new[mode], old[mode], weights)
        _check(
            all(changes[k] == v for k, v in out["methods"][mode].items()),
            "unmatched stress controls",
        )
        out["methods"][mode] = changes
    return out


def summarize(records, *, extended=False):
    """Aggregate the registered panel in canonical order without exposing response IDs.

    A high four-token or continuation confidence uses a per-response
    geometric mean at least 0.9. Continuation means cover slots 2 through 4.
    Negative controls have no invented target. The caller binds the order
    and inference identity to the private response receipt.
    """
    _check(
        type(records) is list and len(records) == score.COUNT, "expected all 240 trials"
    )
    # Snapshot all input scalars before accessing the synthetic scorer.
    # The new string ordering makes commitment-minus-literal, commitment-minus-
    # posterior and commitment-minus-fixed_commitment explicit signed contrasts.
    modes = (*MODES, "literal", "fixed_commitment", "commitment") if extended else MODES
    frozen = tuple(_freeze(r, modes) for r in records)
    views = {m: _projection(frozen, m) for m in modes[1:]}
    groups = {k: [] for k in panel.CONDITIONS}
    for trial, (_, label) in zip(frozen, panel.cases(), strict=True):
        groups[label.condition].append((trial, label))
    signals = {k: {m: _signals(rows, m) for m in modes} for k, rows in groups.items()}
    full, small = score._weights(), score._weights(crowd=True)
    conditions = {
        k: _condition(views, k, v, small if k in panel.CROWD else full)
        for k, v in signals.items()
    }
    # Each stress condition has one q=0, x=0 comparison per included family.
    controls = {}
    for name in (*panel.NEGATIVES, *panel.CROWD):
        take = np.array([4 * label.family for _, label in groups[name]])
        baseline = {
            m: {k: v[take] for k, v in values.items()}
            for m, values in signals["main"].items()
        }
        key = name + "_minus_main"
        controls[key] = _control(
            views,
            ("controls", key),
            signals[name],
            baseline,
            small if name in panel.CROWD else full,
        )
    crowd = _control(
        views, ("crowd",), signals["crowd_late"], signals["crowd_early"], small
    )
    ref = views["intermediate"]
    topology = {
        k: _join(views, "topology", k) for k in ref["topology"] if k != "strata"
    }
    topology["strata"] = {
        k: _join(views, "topology", "strata", k) for k in ref["topology"]["strata"]
    }
    return dict(
        split=ref["split"],
        version="cue-commitment-stress-v1" if extended else "cue-mixture-stress-v1",
        panel_version=panel.VERSION,
        panel_sha256=panel.PIN,
        cases=score.COUNT,
        threshold=THRESHOLD,
        bootstrap=ref["bootstrap"],
        primary=_primary(views, signals["main"], full),
        conditions=conditions,
        controls=controls,
        crowd=crowd,
        topology=topology,
    )
