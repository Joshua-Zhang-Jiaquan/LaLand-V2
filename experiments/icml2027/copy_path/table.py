"""Audit one witnessed public copy-path aggregate and render Markdown without model imports."""

from argparse import ArgumentParser
from math import log
from pathlib import Path
from runpy import run_path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from short_report_262 import (
    GROUPS,
    SLOTS,
    at_most,
    count,
    estimate,
    evidence,
    interval,
    keys,
    near,
    number,
    require,
    values,
)
from short_report_262.__main__ import LABELS, fmt, interval as bounds, row
from short_report_262.evidence import digest, exact, file_hash, pin, read

PLAN = "5eb34cc168bdaad653d91fa70e2f92d4447c8213e517072061bdc86a5d10fde9"
STAGES = {
    11650: (262144, 131328, "short_report_262/trained-11650.json"),
    11778: (524288, 266240, "short_endpoint/trained-11778.json"),
}
CONTROLS = ("near", "full", "local", "fixed", "scalar", "buffer", "exchange")
PATHS = (*CONTROLS, "keyed")
LABEL = dict(
    zip(
        PATHS,
        (
            "Local posterior B",
            "Original full posterior",
            "Track local positions",
            "No carry",
            "Unkeyed carry",
            "Track buffered positions",
            "Exchange opening",
            "Track full positions",
        ),
        strict=True,
    )
)
ACTIVITY = (
    "match",
    "inherited",
    "remote_inherited",
    "correct_remote_inherited",
    "different_distribution",
)
EPS = 1e-12


def implementation():
    """Use the file order in copy_path.run.code without importing its dependencies."""
    files = (
        "copy_path/__init__",
        "copy_path/run",
        "copy_path/analysis",
        "copy_path/reference",
        "short_reader_262/index",
        "../hl-block200/data",
        "donor_65/members",
        "suffix_cache/index",
        "suffix_cache/engine",
        "suffix_cache/oracle",
        "dual_history/__init__",
        "window_gain/__init__",
        "short_report_262/evidence",
    )
    return digest(evidence.hashes(files))


def _parent(stage, expected, source):
    path = ROOT / STAGES[stage][2]
    require(file_hash(path) == expected, "published parent differs")
    if stage == 11650:
        require(source is None, "unexpected final replay")
        record, complete = evidence.verify(path, expected, publication=True)
        require(complete is True, "incomplete four-reader evidence")
        return record
    require(pin(source), "missing final replay hash")
    # Loading short_endpoint as a package would also import the numerical runner.
    checker = run_path(str(ROOT / "short_endpoint/table.py"))
    return checker["verify"](path, expected, source)


def _activity(activity, counts):
    keys(activity, ("all", *GROUPS))
    for name, x in activity.items():
        keys(x, ACTIVITY)
        m, h, r, c, d = (
            count(x[k], 10240 if name == "all" else 5120) for k in ACTIVITY
        )
        old = counts[name]
        hits, correct = old["any_remote"], old["true_remote"]
        # Every active recipient has a first match with no earlier credit. An
        # inherited remote winner needs a correct remote predecessor one step ago.
        require(
            max(hits, old["changed_buffer"], old["changed_local"]) <= m
            and c <= r <= h
            and max(h, d) <= m - (m + 255) // 256
            and r <= min(correct, hits - (hits + 255) // 256)
            and c <= correct - (correct + 255) // 256,
            "impossible posting or continuation counts",
        )
    for k in ACTIVITY:
        require(
            activity["all"][k] == sum(activity[d][k] for d in GROUPS),
            "activity by language",
        )


def _signs(x, control, candidate):
    p, n, t = (count(x[k], 20) for k in ("better", "worse", "tied"))
    cut = count(x["excluded"], 3)
    require(p + n + t == 20 and cut == min(p, 3), "pair sign or exclusion count")
    m, en, zh = values(x)
    med, rest = number(x["median"]), number(x["trimmed"])
    for sign, total in ((1, p), (-1, n)):
        # A tied observation can still contribute up to EPS to a mean.
        domains = [sign * en, sign * zh]
        need = sum(v > EPS for v in domains)
        require(need <= total <= 18 + need, "language means disagree with signs")
        if total == 0:
            require(
                max(sign * v for v in (m, med, *x["ci95"])) <= EPS + 1e-26,
                "one-sided contrast disagrees with signs",
            )
        if total > 10:
            require(sign * med > EPS, "wrong median direction")
        if total == 10 and min(p, n) < 10:
            require(sign * med > 0, "wrong median sign")
        if total == 20:
            require(
                min(sign * v for v in (m, rest, *x["ci95"])) >= EPS - 1e-26,
                "wrong direction",
            )
    if max(p, n) < 10:
        require(abs(med) <= EPS, "expected a tied median")
    at_most(10 * med, 20 * control["mean"])
    at_most(-10 * med, 20 * candidate["mean"])
    at_most(rest, m)
    if not cut:
        require(near(rest, m), "changed mean without exclusions")
    if p == cut:
        require(rest <= EPS + 1e-26, "positive residual without positive pairs")
    if not n:
        require(rest >= -EPS - 1e-26, "negative residual without negative pairs")
    removed = 20 * m - (20 - cut) * rest
    at_most(cut * max(0, en, zh, med), removed)
    at_most(removed, 20 * control["mean"])
    if cut:
        # Remaining positives cannot exceed the mean of the removed positives.
        ceiling = p * removed / cut + t * EPS
        at_most(10 * (max(0, en) + max(0, zh)), ceiling)
        at_most(20 * m + 10 * max(0, -med), ceiling)


def _section(section, parent, slot, maxima, activity):
    keys(section, ("levels", "contrasts", "radius"))
    levels, effects = section["levels"], section["contrasts"]
    keys(levels, PATHS)
    keys(effects, CONTROLS)
    radius = number(section["radius"], 0)
    for x in levels.values():
        estimate(x)
    for k, prior in (("near", "short.local"), ("full", "short.full")):
        x, ref = levels[k], parent["paths"][prior]
        require(
            all(
                abs(a - b) <= 2e-10
                for a, b in zip(
                    (*values(x), *x["ci95"]), (*values(ref), *ref["ci95"]), strict=True
                )
            ),
            "changed parent levels or paired intervals",
        )
    # The sequence bound applies only to complete prefixes. Each individual
    # step keeps at least 1/16 of B, or 31/32 with no continuation credit.
    base = levels["near"]
    for k in PATHS[2:]:
        bound = (
            maxima[k] / 256 if slot == "all" else log(32 / 31 if k == "fixed" else 16)
        )
        control = levels[k]
        for v, b in zip(
            (*values(control), *control["ci95"]),
            (*values(base), *base["ci95"]),
            strict=True,
        ):
            at_most(v, b + bound)
    target = levels["keyed"]
    ceiling = 0.0
    for k, x in effects.items():
        keys(
            x,
            (
                "mean",
                "by_domain",
                "ci95",
                "band95",
                "better",
                "worse",
                "tied",
                "median",
                "excluded",
                "trimmed",
            ),
        )
        core = {s: x[s] for s in ("mean", "ci95", "by_domain")}
        m, lo, hi = estimate(core, signed=True)
        control = levels[k]
        require(
            all(
                near(v, left - right)
                for v, left, right in zip(
                    values(x), values(control), values(target), strict=True
                )
            ),
            "wrong paired gain",
        )
        band = interval(x["band95"])
        require(band == [m - radius, m + radius], "wrong simultaneous interval")
        at_most(lo, band[1])
        at_most(band[0], hi)
        at_most(hi, 10 * control["mean"])
        at_most(-lo, 10 * target["mean"])
        ceiling = max(ceiling, 10 * control["mean"] - m, 10 * target["mean"] + m)
        _signs(x, control, target)
        if k == "near":
            penalty = maxima["keyed"] / 256 if slot == "all" else log(16)
            at_most(-min(lo, x["median"], x["trimmed"]), penalty)
        if k != "exchange":
            sites = activity["inherited" if k == "fixed" else "match"]
            require(
                x["better"] + x["worse"] <= sites, "effect without a supporting match"
            )
    at_most(radius, ceiling)


def _verify(data, expected):
    stage = data["step"]
    require(type(stage) is int and stage in STAGES, "unsupported checkpoint")
    require(file_hash(ROOT / "copy_path/DESIGN.md") == PLAN, "changed registration")
    meta = dict(
        version="copy-path-v1",
        step=stage,
        design=PLAN,
        implementation=implementation(),
        arm="F2",
        seed=42,
        split="development",
        population="constructed",
        select=False,
        width=STAGES[stage][0],
        pairs=20,
        targets=10240,
    )
    keys(
        data,
        {
            *meta,
            "parent",
            "archive",
            "source",
            "numpy",
            "bootstrap",
            "results",
            "criteria",
            "max_error",
            "max_prefix",
            "activity",
        },
    )
    exact(data, meta)
    pins = [expected, data["parent"], data["archive"]]
    if stage == 11778:
        pins.append(data["source"])
    require(all(map(pin, pins)) and len(set(pins)) == len(pins), "wrong custody hashes")
    parent = _parent(stage, data["parent"], data["source"])
    exact(
        parent,
        {
            k: data[k]
            for k in (
                "step",
                "archive",
                "arm",
                "seed",
                "split",
                "population",
                "select",
                "pairs",
                "targets",
                "numpy",
            )
        },
    )
    require(
        digest(data["bootstrap"])
        == digest(dict(seed=42, draws=10000, clusters=20, per_language=10)),
        "different draws",
    )
    maxima = data["max_prefix"]
    keys(maxima, PATHS[2:])
    require(
        number(data["max_error"], 0) < 2e-10
        and all(number(x, 0) <= log(2) + 2e-10 for x in maxima.values()),
        "numerical audit",
    )
    _activity(data["activity"], parent["results"]["counts"])
    parts = data["results"]
    keys(parts, SLOTS)
    for slot in SLOTS:
        _section(
            parts[slot],
            parent["results"]["outcomes"][slot],
            slot,
            maxima,
            data["activity"]["all"],
        )
    for key in ("levels", "contrasts"):
        for k in parts["all"][key]:
            bins = [values(parts[s][key][k]) for s in SLOTS]
            require(
                all(
                    near(total, (first + 31 * later) / 32)
                    for total, first, later in zip(*bins, strict=True)
                ),
                "slot reconstruction",
            )
    wins = [k for k in CONTROLS if parts["all"]["contrasts"][k]["band95"][0] > 0]
    criteria = dict(
        positive_lower=wins,
        existing=all(k in wins for k in ("near", "full")),
        position=all(k in wins for k in ("fixed", "scalar")),
        distance=all(k in wins for k in ("local", "buffer", "exchange")),
        all_seven=len(wins) == 7,
    )
    require(digest(criteria) == digest(data["criteria"]), "decision mismatch")


def verify(path, expected):
    """Authenticate one copy-path result and its exact published parent. Return the result."""
    require(pin(expected), "independent SHA-256 required")
    try:
        data = read(Path(path), expected)
        digest(
            data
        )  # Reject nonfinite values anywhere, even before checking the schema.
        _verify(data, expected)
        return data
    except (KeyError, IndexError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError("malformed copy-path evidence") from exc


def render(path, expected):
    data = verify(path, expected)
    step = data["step"]
    width, buffered, parent = STAGES[step]
    role = "Primary" if step == 11778 else "Exploratory"
    results = data["results"]
    rules = data["criteria"]
    candidate = results["all"]["levels"]["keyed"]["mean"]
    lines = [
        "# Tracking a passage across successive predictions",
        "",
        f"**{role} development comparison at step {step:,}.** F2 with a 4,096-position neural "
        f"window and a {width:,}-position continuation index scored **{candidate:.6f} nats per "
        "target** with position tracking. All paths use the same local neural scores.",
        "",
        "| Question | Required comparisons | Positive lower bounds throughout |",
        "|---|---|---|",
    ]
    for key, question, controls in (
        (
            "existing",
            "Improvement over both existing policies",
            "Local and full posteriors",
        ),
        ("position", "Added value of tracking position", "No carry and unkeyed carry"),
        ("distance", "Added value of distant entries", "Local, buffer and exchange"),
        ("all_seven", "Joint advantage", "All seven controls"),
    ):
        lines.append(row(question, controls, "Yes" if rules[key] else "No"))
    lines.extend(
        [
            "",
            "The reference B combines the native 4K reader with a local continuation index. "
            "The candidate shares prior probability equally between B and a predictor that "
            "tracks up to four earlier positions. A correct successor can pass credit to the "
            "next position in the same passage. The controls change the history or the carry rule. "
            "All new policies keep the same outer mixture with B.",
            "",
            f"The buffer retains {buffered:,} positions. Exchange replaces the first "
            f"{width - buffered:,} positions with the partner’s opening. The closest replaced "
            f"successor lies {buffered - 255:,} positions before the first target. Widths include "
            "the 256 targets, and lookup sees only previously accepted tokens.",
            "",
            "## Paired gains",
            "",
            "Each gain subtracts the candidate loss from the control loss. Positive values favor "
            "tracking full-history positions. The intervals use 10,000 shared bootstrap draws of whole "
            "reciprocal pairs within language, ten English and ten Chinese pairs per draw, PCG64 seed 42. "
            "Each simultaneous band uses the 95th percentile of the largest absolute centered error "
            "across seven contrasts in that slot group. Only strictly positive lower bounds for the "
            "all-target bands count toward the decisions. A missed threshold leaves the claim open.",
            "",
            "Pair signs use a tie tolerance of 10⁻¹² nats per target. The final columns remove "
            "up to three pairs with the largest positive effects and show the remaining mean. "
            "This sensitivity check and the first and later slots are descriptive.",
        ]
    )
    for slot in SLOTS:
        lines.extend(
            [
                "",
                f"### {LABELS[slot]}",
                "",
                "| Control | Gain | Paired 95% CI | Simultaneous 95% band | English | Chinese "
                "| Pairs + / − / = | Median | Removed | Remaining mean |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for k in CONTROLS:
            x = results[slot]["contrasts"][k]
            lines.append(
                row(
                    LABEL[k],
                    fmt(x["mean"]),
                    bounds(x["ci95"]),
                    bounds(x["band95"]),
                    *(fmt(x["by_domain"][d]) for d in GROUPS),
                    " / ".join(str(x[sign]) for sign in ("better", "worse", "tied")),
                    fmt(x["median"]),
                    x["excluded"],
                    fmt(x["trimmed"]),
                )
            )
    lines.extend(
        [
            "",
            "## Prediction loss",
            "",
            "| Policy | Mean NLL | Paired 95% CI | English | Chinese | First slot | Later slots "
            "| Maximum prefix excess over B (nats) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for k in PATHS:
        x = results["all"]["levels"][k]
        lines.append(
            row(
                LABEL[k],
                f"{x['mean']:.6f}",
                "[%.6f, %.6f]" % tuple(x["ci95"]),
                *(f"{x['by_domain'][d]:.6f}" for d in GROUPS),
                *(f"{results[s]['levels'][k]['mean']:.6f}" for s in ("first", "later")),
                fmt(data["max_prefix"][k]) if k in data["max_prefix"] else "—",
            )
        )
    lines.extend(
        [
            "",
            "The six new policies have a log(2) nat excess bound from the start of each suffix. "
            "It does not apply to arbitrary interior spans. The final column includes the empty prefix. "
            f"The largest absolute difference from the independent probability calculation was "
            f"{data['max_error']:.4g} nats per prediction.",
            "",
            "## How often did a match continue?",
            "",
            "Each count is a target site. Remote carry means a winner in the exchanged region "
            "inherited credit in the intact stream. A correct remote carry matched the target ID. "
            "The last column counts sites where the keyed and unkeyed mixtures differed by over "
            "10⁻¹² in half the sum of absolute coefficient differences over B and token masses.",
            "",
            "| Language | Targets | Match | Carry | Remote carry | Correct remote carry | Different mixture |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for d in ("all", *GROUPS):
        lines.append(
            row(
                d.title(),
                10240 if d == "all" else 5120,
                *(data["activity"][d][k] for k in ACTIVITY),
            )
        )
    lines.extend(
        [
            "",
            "## Scope and verification",
            "",
            "These 40 packed development histories share one training seed and recur at both checkpoints. "
            "The stages differ in weights and width. Direct copying and cross-source repetition may explain "
            "gains. The comparison cannot establish distant reasoning by the trained network, performance "
            "on unseen documents, a hardware speedup or eligibility to scale.",
            "",
            f"The [protocol](DESIGN.md) reuses the [published parent](../{parent}). The public audit "
            "checks commitments and necessary aggregate identities. Reproducing individual postings, "
            "probability updates, exclusions and resampled intervals requires the private replay.",
            "",
            f"Aggregate SHA-256 `{expected}`",
            "",
            f"Parent SHA-256 `{data['parent']}`",
        ]
    )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("path", type=Path)
    cli.add_argument("--sha256", required=True)
    args = cli.parse_args()
    try:
        print(render(args.path, args.sha256), end="")
    except (ValueError, OSError) as exc:
        cli.error(str(exc))
