"""Case-free result table. Validate the calculation, work breakdown and provenance."""

from hashlib import sha256
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PINS = {
    10882: "671f1e822796d2f03639c550eb5d980a5e8a869121022f9352e71e52e3736cfe",
    11394: "fc37542ce4ed4949e8f4fe0fc08e30d28bbd4aa85da396bfd555935aa5572bb7",
}
PRIMARY = (
    ("original_global_gain", "Global pointer minus mix"),
    ("original_restricted_gain", "Restricted pointer minus mix"),
    ("original_short_gain", "65K crop minus mix"),
    ("mixed_identity", "Exchanged minus original mix"),
)
EXTRA = (
    ("original_deployed_gain", "Archived FP32 global minus mix"),
    ("original_complete_gain", "Both full predictions minus mix"),
    ("original_complete_fp32_gain", "Both archived FP32 predictions minus mix"),
    ("original_rounding", "FP32 minus FP64 global"),
)


def check(ok):
    if not ok:
        raise ValueError("inconsistent dual-pointer measurement")


def take(p, expected):
    check(not p.is_symlink() and p.is_file())
    raw = p.read_bytes()
    check(sha256(raw).hexdigest() == expected)
    return json.loads(raw)


def validate(summary, rec, step):
    audit, w, a = rec["check"], rec["work"], rec["archive"]
    h = a["binding"]
    original = take(ROOT.parent / f"source_131/evidence/step-{step}.json", h["source"])
    check(
        original["binding"] == h["native"]
        and original["ordered"] == h["ordered"]
        and h["source_receipt"] == original["receipt"]
        and h["native"]["step"] == step
        and h["native"]["not_before"] == 11395
        and h["native"]["arm"] == "F2"
        and h["native"]["split"] == "training"
        and h["native"]["seed"] == 42
        and a["pairs"] == 36
        and audit["verified_estimates"] == 18
        and 0 <= audit["max_abs_error"] < 1e-11
        and w["total"] == {"denoise": 160, "tiles": 664, "vocabulary_rows": 42496}
        and w["main"]["histories"] == a["histories"] == 144
        and a["mutations"] == 8
        and a["dense_positions"] == 256
        and a["native_terms"] == 73728
    )
    bounded = summary["effects"]["all"]
    criteria = {key: bounded[key]["ci95"][0] > 0 for key, _ in PRIMARY}
    criteria["mixing"] = (
        criteria["original_global_gain"] and criteria["original_restricted_gain"]
    )
    criteria["extension"] = (
        criteria["original_short_gain"] and criteria["mixed_identity"]
    )
    criteria["joint"] = criteria["mixing"] and criteria["extension"]
    check(criteria == summary["criteria"] == audit["criteria"])
    for kind in ("original", "donated"):
        record = summary["addresses"][kind]
        check(record["total_blocks"] == 576)
        address = record["slots"]["all"]["global"]
        check(
            sum(address["changed_blocks"]) == record["changed_blocks"]
            and sum(address["changed_tokens"]) == 32 * record["changed_blocks"]
            and sum(address["all_pairs"]) == 36
            and address["unchanged"] == 0
            and math.isclose(
                address["positive"] + address["negative"],
                bounded[kind + "_global_gain"]["mean"],
                abs_tol=2e-12,
            )
        )


def interval(x):
    lo, hi = x["ci95"]
    return f'{x["mean"]:+.6f} [{lo:+.6f}, {hi:+.6f}]'


def section(name, effects):
    out = [
        f"## {name}",
        "",
        "| Contrast | All targets [95%] | First slots [95%] | Later slots [95%] | English | Math |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, label in PRIMARY + EXTRA:
        cells = [interval(effects[part][key]) for part in ("all", "first", "later")]
        by = effects["all"][key]["by_domain"]
        cells.extend(f"{by[k]:+.6f}" for k in ("en", "math"))
        out.append("| " + " | ".join([label, *cells]) + " |")
    return out


def build():
    reports = []
    stages = list(PINS)
    check(stages in ([10882], [10882, 11394]))
    for i, (step, pin) in enumerate(PINS.items()):
        report = take(ROOT / f"evidence/step-{step}.json", pin)
        check(
            report["steps"] == stages[: i + 1]
            and report["split"] == "training"
            and report["primary_step"] == 11394
        )
        points = report["endpoints"]
        result = report["results"]
        check(
            len(points) == i + 1 and result["draws"] == 10000 and result["pairs"] == 36
        )
        validate(result["current"], points[-1], step)
        if i:
            check(
                result["previous"] == reports[0]["results"]["current"]
                and points[0] == reports[0]["endpoints"][0]
            )
        reports.append(report)
    out = [
        "# Two address ranges on a shared F2 prediction",
        "",
        "Values are nats per token on scheduled training inputs. Positive comparator differences favor the mixture. Positive exchange differences favor the original history. Intervals use the same 10,000 draws of 36 reciprocal pairs, three English and 33 math. The first four rows determine the criteria.",
        "",
    ]
    for step, report in zip(stages, reports, strict=True):
        r = report["results"]["current"]
        a = r["addresses"]["original"]
        d = a["slots"]["all"]["global"]
        wins, ties, losses = d["changed_blocks"]
        out += section(f"[Step {step:,}](evidence/step-{step}.json)", r["effects"])
        out += [
            "",
            f'Of 576 original blocks, {a["changed_blocks"]} changed address pairs in {a["recipients"]} histories. Against the global pointer, the mix improved {wins} changed blocks, tied {ties} and worsened {losses}. The remaining blocks contributed exactly zero.',
            "",
        ]
        out.append(
            " · ".join(
                f'{k.capitalize()} criterion {"met" if r["criteria"][k] else "unmet"}'
                for k in ("mixing", "extension", "joint")
            )
        )
        out.append("")
    if len(stages) == 2:
        out += section(
            "Paired change after 131K training",
            reports[-1]["results"]["change"]["effects"],
        )
    else:
        out.append(
            "Step 10,882 precedes the 131K training stage. The primary endpoint at 11,394 is pending."
        )
    return "\n".join(out)


if __name__ == "__main__":
    print(build())
