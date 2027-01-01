"""Offline reconstruction of signed public summaries. Requires a separately witnessed digest."""

from argparse import ArgumentParser
import math
from pathlib import Path

from restart_audit import check, digest, file_hash, read


HERE = Path(__file__).resolve().parent
SOURCE = {
    10882: "b7fe18366a7e27810f0d31ddc5c42b0f506c5ab33d36c6f89995ab9f74c1b00a",
    11394: "e02808388ad10ffefa55dea53fc04261da29bbae8613a9a4220a1dae6abcbd8b",
}
PRIMARY = {
    "vs_full": "Full weight on old writes",
    "vs_reset": "Erase old writes",
    "identity": "Exchange distant text",
    "vs_short": "Crop to 65K",
    "vs_global": "Global 131K reader",
}
AUX = {"state_only": "State at fixed count", "vs_count": "Count at fixed state"}
DIFF = {
    "vs_full": ("full", "half"),
    "vs_reset": ("reset", "half"),
    "identity": ("half_exchanged", "half"),
    "vs_short": ("short", "half"),
    "vs_global": ("global", "half"),
    "state_only": ("full", "count"),
    "vs_count": ("count", "half"),
    "reset_minus_short": ("reset", "short"),
}
STAGES = {"earlier": "10,882", "primary": "11,394", "change": "Change"}
PARTS = ("all", "first", "later")


def values(x):
    return x["mean"], x["by_domain"]["en"], x["by_domain"]["math"]


def equal(a, b):
    check(abs(a - b) <= 1e-12, "inconsistent loss or averaging")


def arithmetic(results):
    for mode in ("live.", "off."):

        def row(stage, slot, name):
            return results[stage][slot][mode + name]

        for slot in PARTS:
            for stage in STAGES:
                for name, (a, b) in DIFF.items():
                    x, y, z = [row(stage, slot, k) for k in (name, a, b)]
                    counts = [x[k] for k in ("positive", "negative", "ties")]
                    mean, en, maths = values(x)
                    low, high = x["ci95"]
                    check(
                        all(type(c) is int and c >= 0 for c in counts)
                        and sum(counts) == 36
                        and math.isfinite(low)
                        and math.isfinite(high)
                        and low <= high,
                        "invalid pair counts or interval",
                    )
                    equal(mean, (3 * en + 33 * maths) / 36)
                    for d, r, s in zip(values(x), values(y), values(z), strict=True):
                        equal(d, r - s)
                    if stage == "change":
                        for early, late, d in zip(
                            *(values(row(t, slot, name)) for t in STAGES), strict=True
                        ):
                            equal(late - early, d)
                    if slot == "all":
                        for total, first, later in zip(
                            *(values(row(stage, q, name)) for q in PARTS), strict=True
                        ):
                            equal(total, (first + 31 * later) / 32)
    flags = {k: results["primary"]["all"]["live." + k]["ci95"][0] > 0 for k in PRIMARY}
    check(
        digest(results["criteria"])
        == digest(dict(positive=flags, conjunction=all(flags.values()))),
        "decision differs",
    )
    return flags


def audit(path, sha):
    record = read(path, sha)
    expected = dict(
        version="aged-linear-contrast-v1",
        step=11394,
        seed=42,
        draws=10000,
        pairs=36,
        domains=dict(en=3, math=33),
        targets=18432,
        split="scheduled_training",
        eligible_for_selection=False,
        source_checks=dict(earlier=36, primary=36),
        code={
            name: file_hash(HERE.parent / f"{src}.py")
            for name, src in (
                ("analysis", "aged_linear/report"),
                ("estimands", "aged_linear/effects"),
                ("paired", "reader_transfer_131/effects"),
            )
        },
    )
    check(digest({k: record[k] for k in expected}) == digest(expected), "wrong population or code")
    for step, pin in SOURCE.items():
        source = read(HERE.parent / f"source_131/evidence/step-{step}.json", pin)
        x = record["endpoints"][str(step)]
        check(
            x["source"] == pin
            and x["source_receipt"] == source["receipt"]
            and x["snapshot"] == source["binding"]["checkpoint"]
            and x["ordered"] == source["ordered"]
            and x["design"] == file_hash(HERE / "DESIGN.md")
            and x["step"] == step
            and x["pairs"] == 36
            and x["histories"] == 72
            and x["matched_targets"] == 18432
            and x["audits"] == x["future_mutations"] == 8
            and 0 < x["mass_min"] <= x["mass_max"] < math.inf
            and (x["background_min"], x["background_max"]) == (65232, 130992)
            and 0 <= x["max_scaled"] <= 64 * 2**-23,
            "incorrect evidence binding",
        )
        for name, key in x["implementation"].items():
            src = HERE.parent / name
            check(
                src.resolve().is_relative_to(HERE.parent) and file_hash(src) == key, "source drift"
            )
    a, b = (record["endpoints"][str(step)] for step in SOURCE)
    check(
        a["ordered"] == b["ordered"]
        and a["implementation"] == b["implementation"]
        and a["snapshot"] != b["snapshot"]
        and a["receipt"] != b["receipt"],
        "unmatched snapshots",
    )
    d = record["results"]
    return d, arithmetic(d)


def display(x):
    lo, hi = x["ci95"]
    return f"{x['mean']:+.6f} [{lo:+.6f}, {hi:+.6f}]"


def render(path, sha):
    d, flags = audit(path, sha)
    rows = d["primary"]["all"]
    count = sum(flags.values())
    verdict = "All five tests passed" if count == 5 else "The combined criterion failed"
    yield "# How much weight should old writes keep?"
    yield ""
    yield (
        f"**{verdict}.** At step 11,394 with copying enabled, {count} of five lower bounds exceeded zero. "
        f"Halving the earlier linear state gave {rows['live.half']['mean']:.6f} nats per target. "
        "The [design](DESIGN.md) fixes recent exact pages and adjusts the effective background count."
    )
    yield ""
    yield "A positive contrast favors the half-weight reader. The state and count comparisons add to the full-weight contrast. The last column counts positive, negative and tied reciprocal pairs."
    yield ""
    yield "| Alternative or component | Difference [95% CI] | English | Math | Block start | Later | + / − / tied |"
    yield "|---|---:|---:|---:|---:|---:|---:|"
    for name, title in (PRIMARY | AUX).items():
        key = "live." + name
        v = rows[key]
        _, en, maths = values(v)
        first, later = (d["primary"][s][key]["mean"] for s in PARTS[1:])
        yield (
            f"| {title} | {display(v)} | {en:+.6f} | {maths:+.6f} | {first:+.6f} | {later:+.6f} | "
            f"{v['positive']} / {v['negative']} / {v['ties']} |"
        )
    for mode, title in (("live.", "With copying"), ("off.", "Without copying")):
        yield ""
        yield "## " + title
        yield ""
        yield "| Alternative or component | Step 10,882 | Step 11,394 | Paired change |"
        yield "|---|---:|---:|---:|"
        for name, label in (PRIMARY | AUX).items():
            yield "| " + label + " | " + " | ".join(
                display(d[s]["all"][mode + name]) for s in STAGES
            ) + " |"
    yield ""
    yield (
        "Each F2 snapshot predates these scheduled training examples. The same 72 histories have "
        "18,432 scored targets. Percentile intervals use 10,000 draws within three English and 33 math "
        "pairs with equal weight per pair. Math dominates the result. Intervals omit multiplicity and "
        "training-seed variation. This one boundary rescaling provides no direct timing, model selection "
        "or held-out evidence. The [aggregate](comparison.json) includes all domain and position splits."
    )
    yield ""
    yield f"Aggregate SHA-256 `{sha}`."


if __name__ == "__main__":
    cli = ArgumentParser(allow_abbrev=False)
    cli.add_argument("--sha256", required=True)
    print("\n".join(render(HERE / "comparison.json", cli.parse_args().sha256)))
