"""Grade a factorial four-prompt family without sending label information to a reader."""

from math import exp, fsum, isfinite
from statistics import fmean

import numpy as np

from .panel import DIGITS, LANGUAGES, PER_LANGUAGE, VERSION, check, fingerprint

MODES = ("live", "feedback_off", "copy_off", "linear_off", "sparse_off", "memory_off")


def edge_margin(table, pairs):
    """Mean log odds of the correct leading digit over the within-pair alternative."""
    return fmean(
        ((table[a][a] - table[a][b]) + (table[b][b] - table[b][a])) / 2
        for a, b in pairs
    )


def grade(family, responses, *, arm=None):
    check(
        len(responses) == 4 and all(set(r) == set(MODES) for r in responses),
        "missing modes",
    )
    if arm in ("F1", "H1"):
        check(
            all(r["live"] == r["feedback_off"] for r in responses),
            "single-read feedback changed",
        )
    result = {}
    column = [DIGITS.index(label[0]) for label in family.labels]
    check(len(set(column)) == 4, "not four distinct choices")
    pages = {p // 16 for p in family.positions}
    for mode in MODES:
        table, seqs = [], []
        both = exposed = alternatives = 0
        for r, prompt, label in zip(
            responses, family.prefixes, family.labels, strict=True
        ):
            pred = r[mode]
            output, dig, ids = pred["generated"], pred["digits"], pred["pages"]
            check(
                set(pred) == {"generated", "digits", "pages"}
                and all(type(v) is list for v in (output, dig, ids))
                and len(output) == 3
                and all(type(t) is int and 0 <= t < 248070 for t in output)
                and len(dig) == 10
                and all(type(t) in (int, float) and isfinite(t) and t <= 0 for t in dig)
                and len(ids) == 2
                and all(type(j) is int and -1 <= j < len(prompt) // 16 - 1 for j in ids)
                and (
                    ids == [-1, -1]
                    if mode in ("sparse_off", "memory_off")
                    else min(ids) >= 0 and ids[0] != ids[1]
                ),
                "invalid generation or route",
            )
            if mode not in ("sparse_off", "memory_off"):
                check(ids == r["live"]["pages"], "unmatched history")
            # Account for the mass of the winning token even if it is not a digit.
            mass = fsum(exp(v) for v in dig)
            if output[0] in DIGITS:
                check(
                    dig[DIGITS.index(output[0])] == max(dig)
                    and mass + (248070 - len(dig)) * exp(max(dig)) >= 1 - 1e-5,
                    "digit disagrees with greedy output",
                )
            else:
                mass += exp(max(dig))
            check(mass <= 1 + 1e-5, "impossible digit probabilities")
            selected = {j for j in ids if j >= 0}
            both += selected == pages
            exposed += any(label[0] in prompt[j * 16 : j * 16 + 16] for j in selected)
            alternatives += any(
                DIGITS[k] in prompt[j * 16 : j * 16 + 16]
                for j in selected
                for k in column
                if DIGITS[k] != label[0]
            )
            seqs.append(tuple(output))
            table.append([dig[k] for k in column])
        hits = [a == b for a, b in zip(seqs, family.labels, strict=True)]
        top = [v.index(max(v)) for v in table]
        # An input-independent score vector gives 1/4 choice credit even on ties.
        choice = fsum(
            float(v[i] == max(v)) / v.count(max(v)) for i, v in enumerate(table)
        )
        result[mode] = dict(
            both_pages=both,
            target_on_selected_page=exposed,
            alternative_on_selected_page=alternatives,
            first=sum(a[0] == b[0] for a, b in zip(seqs, family.labels, strict=True)),
            exact=sum(hits),
            joint=int(all(hits)),
            choice=choice,
            joint_choice=int(
                all(i == top[i] and v.count(max(v)) == 1 for i, v in enumerate(table))
            ),
            first_nll=-fmean(v[i] for i, v in enumerate(table)),
            x_margin=edge_margin(table, ((0, 2), (1, 3))),
            y_margin=edge_margin(table, ((0, 1), (2, 3))),
        )
    return result


def summarize(items, panel):
    """Retain matched groups for all resampling. Emit no prompts, labels or predictions."""
    expected = [(lang, i) for lang in LANGUAGES for i in range(PER_LANGUAGE)]
    check([(r["language"], r["index"]) for r in items] == expected, "panel coverage")
    check(fingerprint([r["pin"] for r in items]) == panel, "different panel")
    results = {}
    for lang in (*LANGUAGES, "all"):
        group = [r["score"] for r in items if r["language"] == lang or lang == "all"]
        aggregate = {}
        for mode in MODES:
            rows = [g[mode] for g in group]
            counts = {
                k: sum(r[k] for r in rows)
                for k in (
                    "both_pages",
                    "target_on_selected_page",
                    "alternative_on_selected_page",
                    "first",
                    "exact",
                    "joint",
                    "joint_choice",
                    "choice",
                )
            }
            means = {
                k: fmean(r[k] for r in rows)
                for k in ("first_nll", "x_margin", "y_margin")
            }
            aggregate[mode] = dict(
                families=len(rows), prompts=4 * len(rows), **counts, **means
            )
        results[lang] = aggregate
    return dict(version=VERSION, panel=panel, results=results)


def contrast(candidate, base, mode="live"):
    """Paired intervals conditional on one checkpoint pair. No promotion decision."""
    check(mode in MODES, "wrong intervention")
    a = [(r["language"], r["index"], r["pin"]) for r in candidate]
    b = [(r["language"], r["index"], r["pin"]) for r in base]
    check(
        a == b
        and [t[:2] for t in a]
        == [(d, i) for d in LANGUAGES for i in range(PER_LANGUAGE)],
        "not paired",
    )
    check(mode == "live" or candidate is base, "interventions require fixed weights")
    rng = np.random.default_rng(2027)
    n = PER_LANGUAGE
    index = rng.integers(0, n, (10000, 2, n)) + np.array([0, n])[None, :, None]
    output = {}
    for name in ("exact", "choice", "first_nll", "x_margin", "y_margin"):
        factor = (
            0.25
            if name in ("exact", "choice")
            else (-1.0 if name == "first_nll" else 1.0)
        )
        diff = np.array(
            [
                factor * (u["score"]["live"][name] - v["score"][mode][name])
                for u, v in zip(candidate, base, strict=True)
            ]
        )
        draws = diff[index].mean((1, 2))
        output[name] = dict(
            gain=float(diff.mean()),
            interval=np.quantile(draws, [0.025, 0.975]).tolist(),
        )
    return output
