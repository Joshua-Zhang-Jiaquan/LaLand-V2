"""Check aggregate identities and render the full joint family."""

from math import fsum, isfinite

from crossed_history.report import _gain, _interval, _name, _table, _turns
from history_profile import GROUPS
from width_trial import _check, _DOMAINS, _positive

PATHS = ("N4", "C4_16", "SX", "RL", "RA", "RP", "R16", "D", "V", "W", "B", "Q",
         "Zero", "Global", "Time", "Cluster", "Swap", "TimeAll", "ClusterAll", "SwapAll")
PAIRS = (("D", "RA"), ("B", "RP"), ("V", "D"), ("W", "D"), ("B", "V"), ("B", "W"),
         ("Q", "D"), ("Zero", "Global"), ("Global", "Time"), ("Time", "Cluster"),
         ("Swap", "Cluster"), ("Time", "TimeAll"), ("Cluster", "ClusterAll"),
         ("TimeAll", "ClusterAll"), ("SwapAll", "ClusterAll"), ("RL", "ClusterAll"),
         ("ClusterAll", "RA"), ("ClusterAll", "R16"), ("SX", "ClusterAll"), ("Q", "Cluster"))
_RULES = (
    ("retains", "Gap to the aligned archive", "17", "Upper < 0.020"),
    ("improves", "Gain over local keys", "16", "Mean ≥ 0.010 and lower > 0"),
    ("organization", "Cluster organization", "14 and 15", "Both means ≥ 0.002 and both lower > 0"),
    ("opportunity", "Global opportunities", "13", "Mean ≥ 0.002 and lower > 0"),
    ("scalar_cost", "8-bit write surprise loss tolerance", "7", "Upper < 0.002"),
)


def _checks(effects):
    def benefit(number, margin):
        row = effects[number - 1]
        return _positive(row) and row["mean"] >= margin

    def tolerance(number, margin):
        row = effects[number - 1]
        return not row["descriptive"] and row["simultaneous"][1] < margin

    return dict(retains=tolerance(17, .02),
                improves=benefit(16, .01),
                organization=benefit(14, .002) and benefit(15, .002),
                opportunity=benefit(13, .002),
                scalar_cost=tolerance(7, .002))


def _close(x, y):
    _check(isfinite(x) and isfinite(y) and abs(x - y) <= 2e-12, "incorrect aggregate gain")


def _count(x, n):
    _check(type(x) is int and 0 <= x <= n, "impossible count")
    return x


def _validate_slice(row, anchor, docs, before, after, mean):
    n = docs * 256
    _check(sum(_count(row[k], docs) for k in ("wins", "ties", "losses")) == docs,
           "incorrect document outcomes")
    shared = before - _count(row["broken"], n)
    _check(0 <= shared == after - _count(row["fixed"], n) <= n - row["fixed"] - row["broken"],
           "impossible correctness table")
    groups = row["groups"]
    _check(set(groups) == set(GROUPS), "incomplete occurrence groups")
    _check(sum(g["targets"] for g in groups.values()) == n, "incorrect occurrence count")
    for key in ("fixed", "broken"):
        _check(sum(g[key] for g in groups.values()) == row[key], "incorrect grouped changes")
    for k, g in groups.items():
        m = _count(g["targets"], n)
        _check(m == anchor["groups"][k]["targets"] and
               _count(g["fixed"], m) + _count(g["broken"], m) <= m, "inconsistent group size")
        _check((g["gain"] is None) == (m == 0), "invalid empty-group mean")
        _close(g["contribution"], g["gain"] * m / n if m else 0.)
    _close(fsum(g["contribution"] for g in groups.values()), mean)


def validate(summary):
    """Check sign, joint limits, counts, partition denominators and unrounded decisions."""
    s = summary
    _check((s["documents"], s["targets"], s["seed"], s["draws"]) == (64, 16384, 177313, 20000)
           and not s["interactions"], "wrong matched panel or resampling family")
    levels, effects = s["losses"], s["effects"]
    _check(tuple(x["path"] for x in levels) == PATHS, "changed reader order")
    _check(tuple((r["left"], r["right"]) for r in effects) == PAIRS, "changed contrast order")
    level = dict(zip(PATHS, levels, strict=True))
    for x in [*levels, *effects]:
        _check(set(x["domains"]) == set(x["by_domain"]) == set(_DOMAINS), "wrong domains")
        _close(x["mean"], fsum(x["domains"].values()) / 4)
    for x in levels:
        _check(min(x["domains"].values()) >= 0 and
               sum(_count(h, 4096) for h in x["by_domain"].values()) == _count(x["correct"], 16384),
               "incorrect level")
    critical = s["critical"]
    _check((critical is None) == all(r["descriptive"] for r in effects)
           and (critical is None or isfinite(critical) and critical > 0), "invalid critical value")
    for r in effects:
        a, b = level[r["left"]], level[r["right"]]
        _close(r["mean"], a["mean"] - b["mean"])
        _check(r["sd"] >= 0 and r["descriptive"] is (r["sd"] == 0), "invalid bootstrap deviation")
        half = 0. if r["descriptive"] else r["sd"] * critical
        lo, hi = r["simultaneous"]
        _close(lo, r["mean"] - half)
        _close(hi, r["mean"] + half)
        lo, hi = r["pointwise"]
        _check(isfinite(lo) and isfinite(hi) and lo <= hi, "invalid pointwise interval")
        _validate_slice(r, effects[0], 64, a["correct"], b["correct"], r["mean"])
        for d in _DOMAINS:
            _close(r["domains"][d], a["domains"][d] - b["domains"][d])
            _validate_slice(r["by_domain"][d], effects[0]["by_domain"][d], 16,
                            a["by_domain"][d], b["by_domain"][d], r["domains"][d])
        domains = list(r["by_domain"].values())
        for k in ("wins", "ties", "losses", "fixed", "broken"):
            _check(sum(x[k] for x in domains) == r[k], "domain totals disagree")
        for g, cell in r["groups"].items():
            pieces = [t["groups"][g] for t in domains]
            for k in ("targets", "fixed", "broken"):
                _check(sum(x[k] for x in pieces) == cell[k], "group totals disagree")
            _close(cell["contribution"], fsum(x["contribution"] for x in pieces) / 4)
    _check(all(type(v) is bool for v in s["checks"].values()) and s["checks"] == _checks(effects),
           "inconsistent archive checks")
    return summary


def _outcomes(row):
    return f"{row['wins']} / {row['ties']} / {row['losses']}"


def _group_tables(lines, rows, domain=None):
    def part(row):
        return row if domain is None else row["by_domain"][domain]

    def cell(g):
        return f"{_gain(g['gain'])} · {_turns(g)}" if g["targets"] else "—"

    first = part(rows[0])["groups"]
    names = tuple(f"{g} ({first[g]['targets']:,})" for g in GROUPS)
    lines.extend(["Contributions to mean loss reduction", ""])
    _table(lines, ("Contrast", *names),
           ((_name(r), *(_gain(part(r)["groups"][g]["contribution"]) for g in GROUPS)) for r in rows))
    lines.extend(["Within-group mean loss reduction and corrected / lost predictions", ""])
    _table(lines, ("Contrast", *names),
           ((_name(r), *(cell(part(r)["groups"][g]) for g in GROUPS)) for r in rows))


def render(summary):
    """Return aggregate-only Markdown in the registered order."""
    s = validate(summary)
    effects = s["effects"]
    critical = "undefined for constant contrasts" if s["critical"] is None else f'{s["critical"]:.7f}'
    lines = [
        "# Which archived signals help the reader?", "",
        "All 20 paths score the same 16,384 supplied targets on 64 reused development histories. "
        "Each contrast subtracts the right loss from the left, in nats per target. Positive values "
        "favor the path on the right. W / T / L counts histories with lower, tied and higher "
        "loss on the right. Corrected / lost counts changes in greedy next-token correctness.", "",
        "## Reader definitions", "",
        "N4 is the 4K native reader. C4_16 and SX use a 4K decoder with 16K calibrated lookup "
        "and shared lexical scoring, respectively. RL uses local semantic keys, RA adds "
        "aligned older keys and RP rotates the older keys. R16 is the full 16K contextual reader.", "",
        "D keeps the exact earlier dot products and write surprise with local opportunity estimates. "
        "V rotates the earlier dot-product columns. W recomputes write surprise with rotated keys. "
        "B applies both changes. Q replaces D's write surprise with an 8-bit value.", "",
        "Zero and Global use one zero key and one mean key, respectively, for earlier dot products. "
        "Time, Cluster and Swap use 384 centers, 8-bit write surprise and local opportunities. "
        "Time uses consecutive blocks of 32. Cluster makes four balanced groups of 32 per "
        "128-position page. Swap rotates those assignments by 64 within each closed page. "
        "TimeAll, ClusterAll and SwapAll add global opportunity estimates using the same centers.", "",
        "## Paired effects", "",
        "One family covers all 20 simultaneous 95% intervals. We resample whole histories "
        "within each of four domains, sharing all 20,000 draws across contrasts at seed 177313. "
        f"The maximum absolute standardized deviation has critical value {critical}. "
        "A dagger marks a contrast constant within domains.", "",
    ]
    _table(lines, ("Row", "Contrast", "Gain", "Pointwise 95%", "Joint 95%", "W / T / L", "Corrected / lost"),
           ((i, _name(r) + (" †" if r["descriptive"] else ""), _gain(r["mean"]),
             _interval(r["pointwise"]), _interval(r["simultaneous"]), _outcomes(r), _turns(r))
            for i, r in enumerate(effects, 1)))
    lines.extend(["## Development checks", "",
                  "Checks use unrounded joint bounds and exclude constant contrasts. Both upper "
                  "limits concern loss tolerances. This repeated development comparison cannot "
                  "establish held-out gains, causal use of distant evidence or serving speed.", ""])
    _table(lines, ("Check", "Rows", "Criterion", "Met"),
           ((name, indices, rule, "Yes" if s["checks"][key] else "No")
            for key, name, indices, rule in _RULES))
    lines.extend(["## Reader levels", "", "Domain cells show mean loss and number correct.", ""])
    _table(lines, ("Path", "Loss", "Correct", "Accuracy", *_DOMAINS),
           ((r["path"], f"{r['mean']:.6f}", f"{r['correct']:,}", f"{r['correct'] / s['targets']:.3%}",
             *(f"{r['domains'][d]:.6f} · {r['by_domain'][d]:,}" for d in _DOMAINS))
            for r in s["losses"]))
    lines.extend(["## Loss differences by domain", ""])
    _table(lines, ("Contrast", *_DOMAINS),
           ((_name(r), *(_gain(r["domains"][d]) for d in _DOMAINS)) for r in effects))
    lines.extend([
        "## Groups by previous occurrence", "",
        "The last earlier occurrence in the 16K history determines the group after scoring. "
        "Inside means within the 4K crop. Boundary means outside the crop and at most "
        "4,096 positions back. Far means more than 4,096 positions back. Unseen means "
        "no prior occurrence. Group counts appear in the headings.", "",
        "Each contribution divides the group's summed gain by all 16,384 targets, or all "
        "4,096 targets in a domain table. The four contributions add to the corresponding "
        "mean before rounding. Within-group means instead use the indicated group sizes. "
        "An em dash indicates an empty group.", "",
    ])
    _group_tables(lines, effects)
    for d in _DOMAINS:
        lines.extend([f"<details><summary>{d} paired outcomes and occurrence groups</summary>", ""])
        _table(lines, ("Contrast", "W / T / L", "Corrected / lost"),
               ((_name(r), _outcomes(r["by_domain"][d]), _turns(r["by_domain"][d])) for r in effects))
        _group_tables(lines, effects, d)
        lines.extend(["</details>", ""])
    return "\n".join(lines)
