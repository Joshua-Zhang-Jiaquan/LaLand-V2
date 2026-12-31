"""Audit public identities and the signs of the matched source intervention."""

from hashlib import sha256
import json
from math import isclose
from pathlib import Path

HERE = Path(__file__).resolve().parent
PINS = {
    10882: "b7fe18366a7e27810f0d31ddc5c42b0f506c5ab33d36c6f89995ab9f74c1b00a",
    11394: "e02808388ad10ffefa55dea53fc04261da29bbae8613a9a4220a1dae6abcbd8b",
}
MEASURES = (
    ("live_length", "65K minus 131K, native"),
    ("live_identity", "Exchanged minus original, native"),
    ("live_forced_identity", "Same ordered pages, pointer enabled"),
    ("off_length", "65K minus 131K, pointer disabled"),
    ("off_identity", "Exchanged minus original, pointer disabled"),
    ("off_forced_identity", "Same ordered pages, pointer disabled"),
    ("linear", "Same pages and pointer disabled, corrected for the zero control"),
    ("zero", "Same pages, pointer and linear paths disabled"),
    ("live_feedback_full", "One minus two queries at 131K, native"),
    ("live_feedback_length", "Second query gain at 131K minus 65K"),
    ("live_feedback_identity", "Second query gain on original minus exchanged"),
    ("off_feedback_full", "One minus two queries at 131K, pointer disabled"),
)


def check(ok):
    if not ok:
        raise ValueError("inconsistent source intervention evidence")


def read(path, pin):
    check(path.is_file() and not path.is_symlink())
    b = path.read_bytes()
    check(sha256(b).hexdigest() == pin)
    return json.loads(b)


def validate(step, item, profile, boundary):
    h = item["binding"]
    a = profile["readers"]["F2"]
    r = item["results"]
    check(
        h["step"] == profile["step"] == boundary["step"] == step
        and h["seed"] == profile["seed"] == boundary["seed"] == 42
        and h["arm"] == boundary["arm"] == "F2"
        and set(profile["readers"]) == {"F2"}
        and h["checkpoint"] == a["checkpoint"] == boundary["checkpoint"]
        and a["reported_gate"] is boundary["reported_gate"] is True
        and profile["split"] == "development"
        and h["split"] == "training"
        and h["trained"]
        == profile["cap"]
        == boundary["width"]
        == {10882: 65536, 11394: 131072}[step]
        and h["scored"] == 131072
        and h["not_before"] == 11395
        and step < 11395
    )
    check(
        r["parents"] == 72
        and r["cluster_counts"] == {"en": 3, "math": 33}
        and r["pairs"] == 36
        and r["targets"] == 18432
        and r["draws"] == 10000
        and r["seed"] == 42
    )
    effects = r["effects"]
    check(set(effects) == {"first", "later", "all"})
    for k, x in effects["all"].items():
        check(x["ci95"][0] <= x["ci95"][1])
        check(
            isclose(
                (3 * x["by_domain"]["en"] + 33 * x["by_domain"]["math"]) / 36,
                x["mean"],
                abs_tol=1e-12,
            )
        )
        check(
            isclose(
                (effects["first"][k]["mean"] + 31 * effects["later"][k]["mean"]) / 32,
                x["mean"],
                abs_tol=1e-12,
            )
        )
    for v in effects.values():

        def m(k):
            return v[k]["mean"]

        for stem in ("live_", "off_"):
            for name, k in (("length", "short"), ("identity", "donated")):
                check(
                    isclose(
                        m(stem + name), m(stem + k) - m(stem + "full"), abs_tol=1e-12
                    )
                )
                check(
                    isclose(
                        m(stem + "feedback_" + name),
                        m(stem + "feedback_full") - m(stem + "feedback_" + k),
                        abs_tol=1e-12,
                    )
                )
        check(isclose(m("linear"), m("off_forced_identity") - m("zero"), abs_tol=1e-12))
    check(
        r["native_both_positive"]
        is all(
            effects["all"][k]["ci95"][0] > 0 for k in ("live_length", "live_identity")
        )
    )
    z = r["zero_control"]
    check(
        r["linear_interpretable"]
        is z["exact"]
        is (
            z["blocks_with_changed_input"]
            == z["targets_different"]
            == z["max_abs"]
            == 0
        )
    )
    return r


def render():
    lines = [
        "# F2 with 131,072 positions from one training record",
        "",
        "Nats per target, with paired 95% intervals over 36 reciprocal pairs. Positive length values favor longer context. Positive exchange values favor the original prefix. First and later mean positions within each block of 32 targets. The original 65K crop selects the ordered pages for the fixed-address controls.",
        "",
    ]
    for step, pin in PINS.items():
        item = read(HERE / f"evidence/step-{step}.json", pin)
        h = item["binding"]
        profile = read(HERE / f"evidence/f2-{step}.json", h["profile"])
        boundary = json.loads(
            (HERE.parent / f"boundary_snapshot/evidence/F2-{step}.json").read_text()
        )
        r = validate(step, item, profile, boundary)
        results = r["effects"]

        def value(key):
            return results["all"][key]["mean"]

        lines.extend(
            [
                f'## Step {step:,} · Trained at {h["trained"]:,}',
                "",
                f"[Aggregate](evidence/step-{step}.json) · [F2 profile](evidence/f2-{step}.json) · [Training boundary](../boundary_snapshot/evidence/F2-{step}.json)",
                "",
                f'Native loss was {value("live_short"):.6f} at 65K, {value("live_full"):.6f} at 131K and {value("live_donated"):.6f} with the distant prefix exchanged. '
                + (
                    "Both native criteria passed."
                    if r["native_both_positive"]
                    else "The joint native criterion failed."
                )
                + " "
                + (
                    "The zero control matched exactly."
                    if r["linear_interpretable"]
                    else "The zero control failed. Suppress mechanism claims."
                ),
                "",
                "| Loss difference | All positions | First | Later |",
                "|---|---:|---:|---:|",
            ]
        )
        for key, title in MEASURES:

            def interval(part):
                row = results[part][key]
                lo, hi = row["ci95"]
                return f'{row["mean"]:+.6f} [{lo:+.6f}, {hi:+.6f}]'

            lines.append(
                "| "
                + title
                + " | "
                + " | ".join(interval(p) for p in ("all", "first", "later"))
                + " |"
            )
        lines.append("")
    return "\n".join(lines).rstrip()


if __name__ == "__main__":
    print(render())
