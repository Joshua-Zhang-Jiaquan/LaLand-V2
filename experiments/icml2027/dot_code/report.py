"""MAIN-DOT-CODE paired development statistics on accepted 16K histories."""

from math import isfinite
from types import FunctionType

import numpy as np

import archive_report
from archive_report.report import _close, _group_tables, _outcomes
from crossed_history.report import _gain, _interval, _name, _table, _turns
from history_profile import GROUPS
from width_trial import _check, _DOMAINS, _keys, _positive

__all__ = ["PATHS", "PAIRS", "summarize", "validate", "render"]

PATHS = ("RL", "RA", "R16", "Q", "Cluster", "ClusterAll", "C2", "C1", "C4", "C8", "T", "Z", "A")
PAIRS = (
    ("RL", "C2"), ("C2", "RA"), ("C2", "Q"), ("Cluster", "C2"), ("ClusterAll", "C2"),
    ("T", "C2"), ("C2", "Z"), ("Z", "Q"), ("C1", "C2"), ("C4", "C2"), ("C8", "C2"),
    ("C2", "A"), ("C2", "R16"),
)
_RULES = (
    ("improves", "Gain over local keys", "1", "Mean ≥ 0.010 and lower > 0"),
    ("retains", "Gap to aligned keys", "2", "Upper < 0.020"),
    ("address", "Gap to exact dot products", "3", "Upper < 0.020"),
    ("organization", "Gain over both cluster controls", "4 and 5",
     "Both means ≥ 0.005 and both lower > 0"),
    ("alignment", "Gain over rotated codes", "6", "Mean ≥ 0.005 and lower > 0"),
)


def _checks(effects):
    def gain(index, threshold):
        row = effects[index - 1]
        return _positive(row) and row["mean"] >= threshold

    def gap(index):
        row = effects[index - 1]
        return not row["descriptive"] and row["simultaneous"][1] < .02

    return dict(improves=gain(1, .01), retains=gap(2), address=gap(3),
                organization=gain(4, .005) and gain(5, .005), alignment=gain(6, .005))


def _bind(fn, **extra):
    """Reuse the registered reducer and checks with a private copy of the namespace."""
    scope = dict(fn.__globals__, PATHS=PATHS, PAIRS=PAIRS, _checks=_checks, **extra)
    return FunctionType(fn.__code__, scope, fn.__name__, fn.__defaults__, fn.__closure__)


_validate_archive = _bind(archive_report.validate)
_SLICE = ("wins", "ties", "losses", "fixed", "broken", "groups")


def _finite(x):
    return type(x) is float and isfinite(x)


def _shape(s):
    """Enforce the aggregate schema, including empty groups and no extra fields."""
    _keys(s, ("documents", "targets", "seed", "draws", "critical", "losses", "effects",
              "interactions", "checks"))
    _check(all(type(s[k]) is int for k in ("documents", "targets", "seed", "draws"))
           and all(type(s[k]) is list for k in ("losses", "effects", "interactions"))
           and (s["critical"] is None or _finite(s["critical"])), "malformed panel")
    for r in s["losses"]:
        _keys(r, ("path", "correct", "mean", "by_domain", "domains"))
    for r in [*s["losses"], *s["effects"]]:
        _keys(r["domains"], _DOMAINS)
        _keys(r["by_domain"], _DOMAINS)
        _check(_finite(r["mean"]) and all(map(_finite, r["domains"].values())),
               "invalid pooled or domain mean")
    for r in s["effects"]:
        _keys(r, ("left", "right", "mean", "domains", "by_domain", "descriptive",
                  "sd", "pointwise", "simultaneous", *_SLICE))
        _check(_finite(r["sd"]), "invalid deviation")
        for key in ("pointwise", "simultaneous"):
            limits = r[key]
            _check(type(limits) is list and len(limits) == 2 and all(map(_finite, limits))
                   and limits[0] <= limits[1], "invalid interval")
        for d in (None, *_DOMAINS):
            row = r if d is None else r["by_domain"][d]
            if d is not None:
                _keys(row, _SLICE)
            _keys(row["groups"], GROUPS)
            for g in row["groups"].values():
                _keys(g, ("targets", "gain", "contribution", "fixed", "broken"))
                _check(_finite(g["contribution"]) and (g["gain"] is None or _finite(g["gain"])),
                       "invalid group mean or contribution")


def _consistency(s):
    """Check vote directions and the C2, Z, Q identities inside each occurrence group."""
    edges = {(r["left"], r["right"]): r for r in s["effects"]}
    for r in s["effects"]:
        if r["descriptive"]:
            for bound in r["pointwise"]:
                _close(bound, r["mean"])
        radius = 0. if r["descriptive"] else r["sd"] * s["critical"]
        _check(r["simultaneous"] == [r["mean"] - radius, r["mean"] + radius],
               "joint limits disagree with stored statistics")
        for domain in (None, *_DOMAINS):
            row = r if domain is None else r["by_domain"][domain]
            mean = r["mean"] if domain is None else r["domains"][domain]
            _check((mean <= 0 or row["wins"]) and (mean >= 0 or row["losses"]),
                   "paired mean contradicts document outcomes")

    level = next(x for x in s["losses"] if x["path"] == "C2")
    for domain in (None, *_DOMAINS):
        minimum = maximum = 0
        rows = {k: v if domain is None else v["by_domain"][domain] for k, v in edges.items()}
        for name in GROUPS:
            cells = {k: row["groups"][name] for k, row in rows.items()}
            direct, first, second = cells["C2", "Q"], cells["C2", "Z"], cells["Z", "Q"]
            _close(direct["contribution"], first["contribution"] + second["contribution"])
            if direct["targets"]:
                _close(direct["gain"], first["gain"] + second["gain"])
            # For three Boolean correctness indicators a target contributes either
            # zero or two disagreements, and net hit changes add along the chain.
            gains = [g["fixed"] - g["broken"] for g in (direct, first, second)]
            changes = [g["fixed"] + g["broken"] for g in (direct, first, second)]
            total = sum(changes)
            _check(gains[0] == gains[1] + gains[2] and total % 2 == 0
                   and 2 * max(changes) <= total <= 2 * direct["targets"],
                   "inconsistent occurrence-group corrections")
            # Every comparison with C2 constrains the same latent number of C2
            # hits in this group, even though the report omits group hit levels.
            low, high = 0, direct["targets"]
            for pair, cell in cells.items():
                if "C2" in pair:
                    right = pair[1] == "C2"
                    low = max(low, cell["fixed" if right else "broken"])
                    high = min(high, cell["targets"] - cell["broken" if right else "fixed"])
            _check(low <= high, "contradictory C2 group hits")
            minimum += low
            maximum += high
        hits = level["correct"] if domain is None else level["by_domain"][domain]
        _check(minimum <= hits <= maximum, "group corrections contradict C2 hit total")


def validate(summary):
    """Return the checked aggregate. The caller authenticates the underlying inputs."""
    try:
        _shape(summary)
        _validate_archive(summary)
        _consistency(summary)
    except (TypeError, KeyError, AttributeError, IndexError, OverflowError) as exc:
        raise ValueError("malformed dot-code summary") from exc
    return summary


_summarize = _bind(archive_report.summarize, validate=validate)


def summarize(loss, hit, membership):
    """Summarize aligned path dictionaries of FP64 NLL and Boolean top-one hits.

    Each matrix has shape (64, 256) in repeating English, Chinese, math and QA order.
    Derive uint8 membership from the full 16K histories with history_profile.bucket
    only after scoring. No target identities or per-document outcomes are returned.
    """
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            return _summarize(loss, hit, membership)
    except FloatingPointError as exc:
        raise ValueError("unrepresentable dot-code statistics") from exc


def render(summary):
    """Render only verified aggregate scores, intervals, checks and occurrence counts."""
    s = validate(summary)
    effects = s["effects"]
    cv = ("undefined for constant contrasts" if s["critical"] is None
          else f'{s["critical"]:.7f}')
    lines = [
        "# MAIN-DOT-CODE development comparison", "",
        "All 13 paths score the same final 256 targets on each of 64 reused development "
        "histories, for 16,384 targets in total. Positive values favor the right path. "
        "Each gain subtracts the right loss from the left in nats per target. W / T / L "
        "counts histories with lower, tied and higher loss on the right. Corrected / lost "
        "counts changes in greedy next-token correctness.", "",
        "## Reader definitions", "",
        "R16 is the full 16K contextual reader. Every other path uses the original 4K F2 "
        "neural history. RL uses local semantic keys. RA adds aligned earlier keys. Q keeps "
        "exact earlier dot products and one byte of write surprise. Cluster and ClusterAll "
        "use balanced groups of earlier keys. RA and ClusterAll use global opportunity "
        "estimates. Q, Cluster and the new paths use local opportunity estimates.", "",
        "C1, C2, C4 and C8 encode 320, 160, 80 and 40 principal coordinates at 1, 2, 4 and "
        "8 bits per coordinate, respectively. Each stores 40 code bytes and one surprise "
        "byte per earlier event. T rotates C2 codes by 6,144 earlier positions while keeping "
        "surprise aligned. Z uses the exact FP32 projection on 160 axes. A applies moment "
        "scaling to C2 using training data alone.", "",
        "## Paired effects", "",
        "One joint 95% family covers all 13 contrasts. The 20,000 paired draws resample "
        "whole histories within the four domains using PCG64 seed 177313. The critical "
        f"value for the largest absolute standardized deviation is {cv}. A dagger marks "
        "a descriptive contrast with zero bootstrap variation.", "",
    ]
    _table(lines, ("Row", "Contrast", "Gain", "Pointwise 95%", "Joint 95%", "W / T / L",
                   "Corrected / lost"),
           ((i, _name(r) + (" †" if r["descriptive"] else ""), _gain(r["mean"]),
             _interval(r["pointwise"]), _interval(r["simultaneous"]), _outcomes(r), _turns(r))
            for i, r in enumerate(effects, 1)))
    lines.extend([
        "## Development checks", "",
        "Each check uses unrounded joint bounds. Descriptive contrasts cannot pass. "
        "An upper limit tests a loss tolerance. These development results cannot establish "
        "held-out gains, causal use of distant evidence or serving speed.", "",
    ])
    _table(lines, ("Check", "Rows", "Criterion", "Met"),
           ((name, rows, rule, "Yes" if s["checks"][key] else "No")
            for key, name, rows, rule in _RULES))
    lines.extend(["## Reader levels", "", "Domain cells show mean loss and number correct.", ""])
    _table(lines, ("Path", "Loss", "Correct", "Accuracy", *_DOMAINS),
           ((r["path"], f"{r['mean']:.6f}", f"{r['correct']:,}",
             f"{r['correct'] / s['targets']:.3%}",
             *(f"{r['domains'][d]:.6f} · {r['by_domain'][d]:,}" for d in _DOMAINS))
            for r in s["losses"]))
    lines.extend(["## Loss differences by domain", ""])
    _table(lines, ("Contrast", *_DOMAINS),
           ((_name(r), *(_gain(r["domains"][d]) for d in _DOMAINS)) for r in effects))
    lines.extend([
        "## Groups by previous occurrence", "",
        "After scoring, the most recent earlier occurrence in the full 16K history determines "
        "the group. Inside means within the 4K crop. Boundary means outside that crop and "
        "at most 4,096 positions back. Far means more than 4,096 positions back. Unseen "
        "means no earlier occurrence. Headings give group sizes.", "",
        "Each contribution divides the group's summed gain by all 16,384 targets or by "
        "all 4,096 domain targets. Contributions sum to the corresponding mean before "
        "rounding. Within-group means use the indicated group size. A dash marks an empty "
        "group.", "",
    ])
    _group_tables(lines, effects)
    for domain in _DOMAINS:
        lines.extend([f"<details><summary>{domain} paired outcomes and occurrence groups</summary>",
                      ""])
        _table(lines, ("Contrast", "W / T / L", "Corrected / lost"),
               ((_name(r), _outcomes(r["by_domain"][domain]), _turns(r["by_domain"][domain]))
                for r in effects))
        _group_tables(lines, effects, domain)
        lines.extend(["</details>", ""])
    return "\n".join(lines)
