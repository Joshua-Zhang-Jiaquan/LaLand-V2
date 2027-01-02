"""Matched controls and a separate frequency-count reduction of shared draws."""

from math import fsum, isclose, log

import numpy as np

from crossed_history.report import _table
from history_profile import GROUPS
from short_report_262 import count, keys, number, require
from width_trial import _DOMAINS, _matrix, _means, _reduce

from . import BASES, MIXES, PATHS


PAIRS = (("base", "select"), ("rotate", "select"), ("pool", "select"),
         ("bag", "select"), ("select", "stop"))
ORDER = tuple((a, x, y) for a in BASES for x, y in PAIRS) + (
    ("difference", "C4_16", "RL"), ("difference", "RL", "RA"),
)


def _close(x, y):
    require(isclose(number(x), y, rel_tol=1e-11, abs_tol=1e-11), "inconsistent mean")


def _bands(docs, s):
    """Validate shared outcomes using a 64-column frequency matrix per bootstrap draw."""
    samples = np.empty((20000, len(ORDER)), np.float64)
    rng = np.random.Generator(np.random.PCG64(177313))
    for start in range(0, len(samples), 500):
        raw = rng.integers(16, size=(500, 4, 16))
        weights = np.empty((500, 64))
        for i in range(16):
            weights[:, 4*i:4*i+4] = np.sum(raw == i, axis=2)
        require((weights.sum(1) == 64).all(), "incorrect draw")
        samples[start:start+500] = (weights @ docs) / 64.
    center = docs.mean(0)
    fixed = (docs.reshape(16, 4, -1) == docs[:4]).all((0, 1))
    samples[:, fixed] = center[fixed]
    scale = samples.std(0, ddof=1)
    fixed |= (np.ptp(samples, axis=0) == 0.) | (scale == 0.)
    scale[fixed] = 0.
    q = None
    if not fixed.all():
        deviations = np.abs((samples[:, ~fixed] - center[~fixed]) / scale[~fixed])
        q = float(np.quantile(deviations.max(1), .95, method="linear"))
    lo, hi = np.quantile(samples, [.025, .975], axis=0, method="linear")
    error = []
    require((q is None) == (s["critical"] is None), "different interval family")
    if q is not None:
        error.append(abs(s["critical"] - q))
    for j, v in enumerate(s["effects"]):
        half = (q or 0.) * scale[j]
        require(v["descriptive"] is bool(fixed[j]), "constant disagrees")
        supplied = [v["mean"], v["sd"], *v["pointwise"], *v["simultaneous"]]
        expected = [center[j], scale[j], lo[j], hi[j], center[j] - half, center[j] + half]
        error.extend(abs(a-b) for a, b in zip(supplied, expected, strict=True))
    largest = float(max(error))
    require(largest <= 1e-9, "independent bootstrap mismatch")
    return largest


def decisions(s):
    checks = {}
    for i, b in enumerate(BASES):
        rows = s["effects"][i*5:i*5+5]
        first, last = rows[0], rows[-1]
        selected = first["mean"] >= .002 and all(
            not row["descriptive"] and row["simultaneous"][0] > 0. for row in rows[:4])
        ruled_out = not first["descriptive"] and first["simultaneous"][1] < .002
        preserves = not last["descriptive"] and last["simultaneous"][0] > -.002
        fewer = 4 * s["work"]["stops"][b]["reads"] <= 3 * 16384
        checks[b] = dict(selection=selected, excluded=ruled_out, retention=preserves,
                         work=fewer, stopped=selected and preserves and fewer)
    return checks


def summarize(results, categories):
    """Each input is an independent history, alternating domains in original order."""
    require(len(results) == 64 and categories.shape == (64, 256)
            and categories.dtype == np.uint8 and categories.max() < 4, "invalid categories")
    for costs, work, checks in results:
        keys(costs, BASES)
        keys(work["stops"], BASES)
        keys(checks, [a + "/" + k for a in BASES for k in MIXES])
        for a in BASES:
            keys(costs[a], PATHS)
    levels = []
    scores, gain, parts = {}, {}, {}
    for b in BASES:
        scores[b] = {k: _matrix(np.stack([v[0][b][k] for v in results])) for k in PATHS}
        for k in PATHS:
            levels.append(dict(anchor=b, arm=k, **_means(scores[b][k].mean(1))))
        gain[b] = scores[b]["base"] - scores[b]["select"]
        parts[b] = {}
        for j, name in enumerate(GROUPS):
            mask = categories == j
            parts[b][name] = dict(targets=int(mask.sum()),
                                  contribution=fsum(gain[b][mask]) / gain[b].size)
    contrasts = []
    for b, l, r in ORDER:
        diff = (gain[l] - gain[r] if b == "difference" else scores[b][l] - scores[b][r])
        vector = diff.mean(1)
        npos, nneg = int((vector > 1e-12).sum()), int((vector < -1e-12).sum())
        labels = dict(anchor=b, left=l, right=r, wins=npos, losses=nneg, ties=64-npos-nneg)
        contrasts.append((labels, vector))
    s = _reduce(levels, contrasts)
    s["count_error"] = _bands(np.column_stack([q for _, q in contrasts]), s)
    s["groups"] = parts
    s["work"] = {k: sum(w[k] for _, w, _ in results) for k in (
        "votes", "reads", "blocks", "occupied", "changed", "atoms", "pool", "bag",
        "edits", "prefixes")}
    s["work"]["stops"] = {
        b: {key: sum(w["stops"][b][key] for _, w, _ in results) for key in ("blocks", "reads")}
        for b in BASES}
    s["numeric"] = {k: {v: max(z[k][v] for _, _, z in results) for v in ("maximum", "peak")}
                    for k in sorted(results[0][2])}
    s["decisions"] = decisions(s)
    return validate(s)


def validate(s):
    keys(s, ("documents", "targets", "draws", "seed", "critical", "losses", "effects",
             "interactions", "count_error", "groups", "work", "numeric", "decisions"))
    require((s["documents"], s["targets"], s["draws"], s["seed"]) == (64, 16384, 20000, 177313)
            and not s["interactions"] and number(s["count_error"], 0.) <= 1e-9, "incorrect panel")
    q = s["critical"]
    if q is not None:
        number(q, 0.)
    levels, gains = {}, {}
    require(len(s["losses"]) == len(BASES) * len(PATHS) and len(s["effects"]) == len(ORDER),
            "incomplete panel")
    keys(s["numeric"], [a + "/" + k for a in BASES for k in MIXES])
    for i, row in enumerate(s["losses"]):
        keys(row, ("anchor", "arm", "mean", "domains"))
        a, k = row["anchor"], row["arm"]
        require(a == BASES[i//6] and k == PATHS[i%6], "incorrect anchor order")
        keys(row["domains"], _DOMAINS)
        values = [number(row["mean"], 0.)] + [number(row["domains"][d], 0.) for d in _DOMAINS]
        _close(values[0], fsum(values[1:])/4)
        levels[a, k] = np.array(values)
        if k != "base":
            test = s["numeric"][a + "/" + k]
            keys(test, ("maximum", "peak"))
            peak = number(test["peak"], 0.)
            require(peak <= log(2 if k == "stop" else 4) + 1e-9
                    and number(test["maximum"], 0.) <= 1e-9, "evidence mismatch")
            require(np.max(levels[a, k] - levels[a, "base"]) <= peak/256 + 1e-9,
                    "regret bound violated")
    keys(s["groups"], BASES)
    counts = None
    for a in BASES:
        gains[a] = levels[a, "base"] - levels[a, "select"]
        parts = s["groups"][a]
        keys(parts, GROUPS)
        current = tuple(count(parts[k]["targets"], 16384) for k in GROUPS)
        require(sum(current) == 16384 and counts in (None, current), "inconsistent groups")
        counts = current
        _close(fsum(number(parts[k]["contribution"]) for k in GROUPS), gains[a][0])
    varying = False
    for (a, x, y), row in zip(ORDER, s["effects"], strict=True):
        keys(row, ("anchor", "left", "right", "mean", "domains", "wins", "losses", "ties",
                   "pointwise", "simultaneous", "sd", "descriptive"))
        require((row["anchor"], row["left"], row["right"]) == (a, x, y), "wrong effect")
        keys(row["domains"], _DOMAINS)
        actual = [row["mean"]] + [row["domains"][d] for d in _DOMAINS]
        expected = gains[x] - gains[y] if a == "difference" else levels[a, x] - levels[a, y]
        for v, w in zip(actual, expected, strict=True):
            _close(v, w)
        sd = number(row["sd"], 0.)
        require(row["descriptive"] is (sd == 0.), "invalid scale")
        varying |= sd > 0.
        lo, hi = row["pointwise"]
        require(number(lo) <= number(hi) and len(row["simultaneous"]) == 2, "invalid range")
        for val, sign in zip(row["simultaneous"], (-1, 1), strict=True):
            _close(val, row["mean"] + sign * (q or 0.) * sd)
        require(sum(count(row[k], 64) for k in ("wins", "losses", "ties")) == 64, "bad signs")
    require(varying == (q is not None), "wrong critical value")
    w = s["work"]
    keys(w, ("votes", "reads", "blocks", "occupied", "changed", "atoms", "pool", "bag",
             "edits", "prefixes", "stops"))
    total = count(w["reads"], 16384)
    require(total == 16384, "missing read")
    hit = count(w["occupied"], total)
    require(hit <= count(w["blocks"], 4 * hit) <= count(w["votes"], 512 * hit)
            and hit <= count(w["atoms"], 128 * w["blocks"])
            and count(w["changed"], total) <= hit, "inconsistent addresses")
    require(64 <= count(w["pool"], 64*6144) <= count(w["bag"], 64*12288), "invalid counts")
    keys(w["stops"], BASES)
    for data in w["stops"].values():
        keys(data, ("reads", "blocks"))
        r = count(data["reads"], total)
        require(64 * 41 <= r and count(data["blocks"], 4*r) <= w["blocks"]
                and w["blocks"] - data["blocks"] <= 4 * (total-r), "bad stop")
    expected = decisions(s)
    keys(s["decisions"], BASES)
    for a in BASES:
        keys(s["decisions"][a], expected[a])
        require(all(s["decisions"][a][k] is v for k, v in expected[a].items()), "wrong decision")
    return s


def render(s):
    validate(s)
    lines = ["# Adding passage lookup to stronger readers", "",
             "All three systems predict the last 256 tokens on the same 64 shifted "
             "development histories. C4_16 is calibrated phrase copy. RL also uses "
             "contextual evidence in the 4K neural window. RA adds keys from the "
             "older 12,288 positions. Pooled counts use the 48 eligible value halves. "
             "Bag counts use the complete opening.", "",
             "An affirmative selection decision requires at least 0.002 nats gain "
             "over the given base and a positive simultaneous lower limit against "
             "the base, rotation and both count controls. Exclusion means the upper "
             "bound is below 0.002. The retention tolerance for stopping is 0.002. "
             "The work check requires skipping at least one quarter of the lookups.", ""]
    labels = ("selection", "excluded", "retention", "work", "stopped")
    _table(lines, ("Base", "Selection", "Excluded", "Retention", "Work", "Advance stop"),
           ((a, *("Yes" if s["decisions"][a][k] else "No" for k in labels)) for a in BASES))
    lines.extend(["## Paired loss differences", "",
                  "Positive differences in nats per target favor the right arm. The two "
                  "difference rows subtract the latter base-to-selection gain from the "
                  "former gain. All 17 comparisons share 20,000 stratified draws of "
                  "whole histories. A dagger marks a zero-scale comparison. Wins "
                  "require a gain above 10⁻¹² and losses a gain below −10⁻¹².", ""])
    def span(interval):
        return f"[{interval[0]:+.7f}, {interval[1]:+.7f}]"

    def name(r):
        return f'{r["anchor"]} / {r["left"]} − {r["right"]}' + ("†" if r["descriptive"] else "")

    _table(lines, ("Comparison", "Gain", "Joint 95%", "Pointwise 95%", "Wins / ties / losses"),
           ((name(r), f'{r["mean"]:+.7f}', span(r["simultaneous"]), span(r["pointwise"]),
             f'{r["wins"]} / {r["ties"]} / {r["losses"]}') for r in s["effects"]))
    lines.extend(["## Gains by domain", ""])
    _table(lines, ("Comparison", *_DOMAINS),
           ((name(r), *(f'{r["domains"][d]:+.7f}' for d in _DOMAINS)) for r in s["effects"]))
    lines.extend(["## Mean losses in nats", ""])
    _table(lines, ("Base", "Arm", "Overall", *_DOMAINS),
           ((r["anchor"], r["arm"], f'{r["mean"]:.7f}',
             *(f'{r["domains"][d]:.7f}' for d in _DOMAINS)) for r in s["losses"]))
    lines.extend(["## Contributions to the change from base to select", "",
                  "Divide each gain sum by all 16,384 targets. The groups depend "
                  "on the last occurrence in the accepted prefix. They never affect ranking.", ""])
    _table(lines, ("Occurrence group", "Targets", *BASES),
           ((g, s["groups"]["RL"][g]["targets"],
             *(f'{s["groups"][a][g]["contribution"]:+.7f}' for a in BASES)) for g in GROUPS))
    w = s["work"]
    lines.extend(["## Additional retrieval work", "",
                  "Each full pass and the corresponding stopped pass use the same "
                  "index of 2,505,276 array bytes per history. The fixed count controls "
                  "need no query. Storage excludes the base reader and workspace.", ""])
    def entry(label, costs):
        return (label, f'{costs["reads"]:,}', f'{costs["blocks"]:,}', f'{128*costs["blocks"]:,}',
                f'{1-costs["reads"]/16384:.2%}')
    _table(lines, ("Schedule", "Lookups", "Blocks", "Value tokens", "Skipped"),
           [entry("Full", w), *(entry(a + " stop", w["stops"][a]) for a in BASES)])
    lines.extend([f'The maximum absolute difference in the independent interval '
                  f'calculation was {s["count_error"]:.3g}. The largest discrepancy '
                  f'from direct likelihood products was '
                  f'{max(r["maximum"] for r in s["numeric"].values()):.3g} nats.', "",
                  "These are retrospective development comparisons. There are no new "
                  "greedy accuracies, deployment timings or long-distance claims.", ""])
    return "\n".join(lines)
