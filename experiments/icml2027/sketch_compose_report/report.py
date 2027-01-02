"""Validate and format the fourteen paired contrasts from aggregate records."""

from math import fsum, isfinite

from crossed_history.report import _gain, _interval, _table, _turns
from history_profile import GROUPS
from width_trial import _check, _DOMAINS, _positive

PATHS = ("LL", "LS", "LF", "LR", "GL", "GS", "GF", "GR", "C", "X", "B", "T")
PAIRS = (("LL", "GL"), ("LS", "GS"), ("LF", "GF"), ("LR", "GR"),
         ("GL", "GR"), ("GS", "GF"), ("GF", "GR"), ("C", "GR"),
         ("GR", "X"), ("GR", "B"), ("GR", "T"))
_LABELS = ("Inside crop", "Across boundary", "Beyond 4,096", "Unseen")
_N = 64 * 256


def _checks(rows):
    def gain(i, threshold):
        row = rows[i - 1]
        return _positive(row) and row["mean"] >= threshold

    def retained(i):
        row = rows[i - 1]
        return not row["descriptive"] and row["simultaneous"][1] < .05

    return dict(complementary=gain(4, .01) and gain(5, .01),
                feedback=gain(7, .002), calibrated=gain(8, .01),
                distant=_positive(rows[3]) and _positive(rows[11]),
                retains_X=retained(9), retains_B=retained(10), retains_T=retained(11))


def _close(a, b):
    _check(isfinite(a) and isfinite(b) and abs(a - b) <= 2e-12, "inconsistent loss summary")


def _count(value, n):
    _check(type(value) is int and 0 <= value <= n, "invalid count")
    return value


def _groups(row, n, mean, before, after, sizes):
    fixed = _count(row["fixed"], n)
    broken = _count(row["broken"], n)
    _check(0 <= after - fixed == before - broken <= n - fixed - broken,
           "incorrect top-one changes")
    g = row["groups"]
    _check(set(g) == set(GROUPS) and sum(sizes.values()) == n, "inconsistent groups")
    for k in GROUPS:
        r = g[k]
        size = _count(r["targets"], n)
        _check(size == sizes[k] and _count(r["fixed"], size) + _count(r["broken"], size) <= size,
               "inconsistent group counts")
        _check((r["gain"] is None) == (size == 0), "undefined within-group gain")
        _close(r["contribution"], r["gain"] * size / n if size else 0.)
    _close(fsum(r["contribution"] for r in g.values()), mean)
    for key in ("fixed", "broken"):
        _check(sum(r[key] for r in g.values()) == row[key], "changes do not sum")


def validate(summary):
    """Reconcile document counts, denominators, directions and simultaneous limits."""
    s = summary
    levels, rows = s["losses"], s["effects"]
    _check((s["documents"], s["targets"], s["draws"], s["seed"]) == (64, _N, 20000, 177313)
           and len(rows) == 14 and not s["interactions"], "wrong simultaneous family")
    _check(tuple(row["path"] for row in levels) == PATHS, "wrong reader sequence")
    scores = dict(zip(PATHS, levels))
    for v in levels:
        _check(set(v["domains"]) == set(v["by_domain"]) == set(_DOMAINS)
               and min(v["domains"].values()) >= 0, "wrong level")
        _close(v["mean"], fsum(v["domains"].values()) / 4)
        _check(_count(v["correct"], _N) == sum(_count(x, _N // 4) for x in v["by_domain"].values()),
               "incorrect hit total")

    critical = s["critical"]
    _check((critical is None) == all(r["descriptive"] for r in rows)
           and (critical is None or isfinite(critical) and critical > 0), "wrong critical value")
    for i, r in enumerate(rows):
        _check(set(r["domains"]) == set(r["by_domain"]) == set(_DOMAINS), "missing domain")
        _close(r["mean"], fsum(r["domains"].values()) / 4)
        _check(r["sd"] >= 0 and r["descriptive"] is (r["sd"] == 0), "wrong constant indicator")
        half = 0. if r["descriptive"] else critical * r["sd"]
        lo, hi = r["simultaneous"]
        _close(lo, r["mean"] - half)
        _close(hi, r["mean"] + half)
        a, b = r["pointwise"]
        _check(isfinite(a) and isfinite(b) and a <= b, "invalid pointwise interval")
        for d in (None, *_DOMAINS):
            counts = r if d is None else r["by_domain"][d]
            mean = r["mean"] if d is None else r["domains"][d]
            docs = 64 if d is None else 16
            _check(sum(_count(counts[k], docs) for k in ("wins", "ties", "losses")) == docs,
                   "incorrect document count")
            if i < len(PAIRS):
                left, right = PAIRS[i]
                _check((r["left"], r["right"]) == (left, right), "wrong pair")
                u, v = scores[left], scores[right]
                expected = u["mean"] - v["mean"] if d is None else u["domains"][d] - v["domains"][d]
                _close(mean, expected)
                before, after = ((a["correct"] if d is None else a["by_domain"][d]) for a in (u, v))
                first = rows[0] if d is None else rows[0]["by_domain"][d]
                sizes = {k: first["groups"][k]["targets"] for k in GROUPS}
                _groups(counts, docs * 256, mean, before, after, sizes)
            elif i < 13:
                group = GROUPS[i - 9]
                _check((r["left"], r["right"], r["group"]) == ("LR", "GR", group), "wrong group")
                ref = rows[3] if d is None else rows[3]["by_domain"][d]
                _close(mean, ref["groups"][group]["contribution"])
            else:
                _check((r["left"], r["right"]) == ("LR − GR", "LF − GF"), "wrong interaction")
                _close(mean, rows[3]["mean"] - rows[2]["mean"] if d is None else
                       rows[3]["domains"][d] - rows[2]["domains"][d])
        for key in ("wins", "ties", "losses"):
            _check(r[key] == sum(t[key] for t in r["by_domain"].values()), "documents do not sum")
        if i < len(PAIRS):
            for group, data in r["groups"].items():
                parts = [a["groups"][group] for a in r["by_domain"].values()]
                for key in ("fixed", "broken", "targets"):
                    _check(data[key] == sum(t[key] for t in parts), "group totals disagree")
                _close(data["contribution"], fsum(t["contribution"] for t in parts) / 4)
    _check(s["checks"] == _checks(rows), "incorrect decisions")


def _name(i):
    if i < len(PAIRS):
        return " − ".join(PAIRS[i])
    return ("LR − GR, beyond 4,096", "LR − GR, unseen", "(LR − GR) − (LF − GF)")[i - 11]


def render(summary):
    """Format the complete paired loss family and descriptive greedy diagnostics."""
    validate(summary)
    s = summary
    rows = s["effects"]
    critical = "undefined for constant contrasts" if s["critical"] is None else f'{s["critical"]:.7f}'
    out = [
        "# Longer lexical history with local semantic keys", "",
        "All twelve paths predict the same final 256 targets in each of 64 reused 16K histories "
        "under the accepted prefix. Loss is in nats per target.",
        "",
        "For LL through GR the neural input and semantic keys cover 4K positions. The first "
        "letter selects local (L) or 16K (G) lexical history. The global version replaces the "
        "local lexical logit correction in the local reader with the longer bounded one. "
        "The second letter denotes lexical only (L), one semantic search (S), a second "
        "search at the same address (F) or a second search with feedback (R).",
        "",
        "C uses a 4K neural input with 16K calibrated copy. X is the crossed contextual "
        "reader with local keys and extended lexical history. B uses the bounded feedback "
        "reader with 16K neural input. T is the full 16K contextual reader.",
        "",
        "## Paired loss contrasts", "",
        "Positive simple differences favor the right reader. W/T/L counts positive, zero and "
        "negative document differences. Fixed / lost counts changes in greedy correctness "
        "from left to right. Rows 12 and 13 use the full denominator, including zero "
        "contributions on documents without that type of target.",
        "",
        f"All 14 contrasts share joint 95% limits from {s['draws']:,} paired document resamples "
        f"within domains, seed {s['seed']}. The maximum standardized absolute deviation has "
        f"critical value {critical}. A dagger marks an effect constant within domains.",
        "",
    ]
    _table(out, ("Row", "Contrast", "Mean", "Pointwise 95%", "Joint 95%", "W/T/L", "Fixed / lost"),
           ((i + 1, _name(i) + (" †" if r["descriptive"] else ""), _gain(r["mean"]),
             _interval(r["pointwise"]), _interval(r["simultaneous"]),
             f"{r['wins']} / {r['ties']} / {r['losses']}", _turns(r) if i < len(PAIRS) else "—")
            for i, r in enumerate(rows)))
    out.extend(["## Development checks", "",
                "Checks use unrounded simultaneous bounds. Constant contrasts cannot pass. "
                "A distant repeat is a descriptive category. These results cannot establish "
                "causal reliance on earlier text or an end-to-end speedup.", ""])
    checks = (
        ("complementary", "Complementary gains", "4 and 5", "Both means ≥ 0.01 and lower bounds > 0"),
        ("feedback", "Feedback", "7", "Mean ≥ 0.002 and lower bound > 0"),
        ("calibrated", "Gain over calibrated copy", "8", "Mean ≥ 0.01 and lower bound > 0"),
        ("distant", "Gain on distant repeats", "4 and 12", "Both lower bounds > 0"),
        ("retains_X", "Gap to X", "9", "Upper bound < 0.05"),
        ("retains_B", "Gap to B", "10", "Upper bound < 0.05"),
        ("retains_T", "Gap to T", "11", "Upper bound < 0.05"),
    )
    _table(out, ("Check", "Rows", "Criterion", "Met"),
           ((label, numbers, rule, "Yes" if s["checks"][key] else "No")
            for key, label, numbers, rule in checks))
    out.extend(["## Loss differences by domain", ""])
    _table(out, ("Contrast", *_DOMAINS),
           ((_name(i), *(_gain(r["domains"][d]) for d in _DOMAINS)) for i, r in enumerate(rows)))

    out.extend(["## Prior occurrences", "",
                "After prediction, the target's last occurrence in the full 16K history "
                "determines its group. Across boundary means outside the crop and at most "
                "4,096 positions back. Unseen means no earlier occurrence. The counts in "
                "the headings sum to 16,384. Each cell divides the group's summed gain by "
                "16,384, so each row sums to its overall mean before rounding.", ""])
    first = rows[0]["groups"]
    group_headers = [f"{label} ({first[k]['targets']:,})" for label, k in zip(_LABELS, GROUPS)]
    _table(out, ("Contrast", *group_headers, "Overall"),
           ((_name(i), *(_gain(r["groups"][k]["contribution"]) for k in GROUPS), _gain(r["mean"]))
            for i, r in enumerate(rows[:len(PAIRS)])))
    out.extend(["Each cell below gives the within-group mean and the fixed / lost counts. "
                "A dash indicates an empty group.", ""])

    def cell(g):
        return f"{_gain(g['gain'])} · {_turns(g)}" if g["targets"] else "—"

    _table(out, ("Contrast", *_LABELS),
           ((_name(i), *(cell(r["groups"][k]) for k in GROUPS))
            for i, r in enumerate(rows[:len(PAIRS)])))
    out.extend(["## Matched reader scores", "",
                "Domain columns show mean loss and number of correct predictions.", ""])
    _table(out, ("Path", "Loss", "Correct", "Top one", *_DOMAINS),
           ((v["path"], f"{v['mean']:.6f}", f"{v['correct']:,}", f"{v['correct'] / _N:.3%}",
             *(f"{v['domains'][d]:.6f} · {v['by_domain'][d]:,}" for d in _DOMAINS))
            for v in s["losses"]))
    return "\n".join(out)
