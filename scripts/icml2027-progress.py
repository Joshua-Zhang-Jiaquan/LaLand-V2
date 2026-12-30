"""Generate the screen digest from public receipts. No scheduler or private case access."""

from pathlib import Path
import argparse
from hashlib import sha256
import json
import math
import re

ROOT = Path(__file__).resolve().parents[1] / "results" / "icml2027"
OBJECTIVES = {"a0r0", "a0r1", "a1r0", "a1r1", "a1r1-w5", "a1r1-w10"}
COUNT = 268435456


def check(ok, why):
    if not ok:
        raise ValueError(why)


def read(path):
    return json.loads(path.read_bytes())


def receipt(record, name):
    check(
        record["receipt"]["id"] == name
        and record["seed"] == 42
        and record["step"] == 512
        and record["positions"] == COUNT
        and record["world"] == 8
        and record["split"] == "development",
        "not an eligible original screen",
    )
    bill = record["receipt"]["scheduler_gpu_hours"]
    check(0 < bill < 1e3, "invalid bill")
    return bill


def collect(root):
    obj = read(root / "objective/objectives.json")
    check(set(obj["checkpoints"]) == OBJECTIVES, "changed objective roster")
    total = 0
    for slot, pin in obj["checkpoints"].items():
        name = "obj-" + slot + "-s42"
        r = read(root / "objective" / (name + ".json"))
        check(r["checkpoint"] == pin, "changed objective")
        total += receipt(r, name)
    group = read(root / "screens/paired.json")
    check(
        group["anchor"] == "17-lexical"
        and group["step"] == 512
        and group["positions"] == COUNT
        and group["seed"] == 42
        and group["split"] == "development",
        "changed matrix",
    )
    rows = []
    for key, m in sorted(group["runs"].items()):
        name = m["arm"]
        check(
            re.fullmatch(r"(?:0[7-9]|[12][0-9]|3[0-8])", key)
            and re.fullmatch(r"s" + key + r"-[a-z0-9-]+-s42", name),
            "unregistered arm",
        )
        path = root / "screens" / (name + ".json")
        check(sha256(path.read_bytes()).hexdigest() == m["report"], "unverified report")
        r = read(path)
        check(
            r["checkpoint"] == m["checkpoint"]
            and r["status"] == "complete"
            and r["intervals"][-1]["last"] == 512,
            "incomplete arm",
        )
        bill = receipt(r, name)
        total += bill
        v = r["intervals"][-1]["development"]
        q = v["linked"]["overall"]["learned"]["exact"] * 512
        nets = [v["domains"][k]["net"] for k in ("english", "chinese")]
        check(
            v["span"] == 16384
            and v["retrieve"]
            and not v["linked"]["oracle"]
            and v["split"] == "development"
            and math.isclose(q, round(q))
            and 0 <= q <= 512
            and all(-20 <= x <= 20 for x in nets),
            "wrong panel",
        )
        rows.append(
            dict(
                slot=key,
                name=name,
                link=f"screens/{name}.json",
                nll=v["causal"],
                profile_busy=r["profiles"][0]["telemetry"]["mean_util_pct"],
                profile_memory=100 * r["profiles"][0]["telemetry"]["mean_memory_fraction"],
                busy=r["receipt"]["telemetry"]["mean_util_pct"],
                memory=100 * r["receipt"]["telemetry"]["mean_memory_fraction"],
                short=v["metrics"]["short"]["nll"],
                correct=round(q),
                net=nets,
                bill=bill,
                rate=r["profiles"][0]["cost"]["measured_positions_per_second"],
            )
        )
    check(
        {f.name for f in (root / "screens").glob("s??-*-s42.json")}
        == {r["name"] + ".json" for r in rows},
        "unlisted endpoint",
    )
    return total, rows


def render(root):
    bill, rows = collect(root)
    pilot = read(root / "phase-a/endpoint-8834.json")
    check(pilot["step"] == 8834 and pilot["gate"]["failure_reasons"], "different pilot decision")
    matrix = read(root / "screens/paired.json")
    complete = len(rows) + 6
    slots = [str(n) for n in range(7, 39) if f"{n:02}" not in matrix["runs"]]
    net = lambda r: sum(r["net"])

    def top(fn, fmt):
        value = min(fn(r) for r in rows)
        return (
            ", ".join(f"[S{r['slot']}]({r['link']})" for r in rows if fn(r) == value)
            + " ("
            + fmt(value)
            + ")"
        )

    benefit = lambda r: r["short"] - r["nll"]
    improved = sum(benefit(r) > 0 for r in rows)
    target = sum(r["busy"] > 90 and r["memory"] > 90 for r in rows)
    steady = sum(r["profile_busy"] > 90 and r["profile_memory"] > 90 for r in rows)
    for row in rows:
        check(
            all(math.isfinite(row[k]) and row[k] > 0 for k in ("nll", "short", "rate"))
            and all(0 <= row[k] <= 100 for k in ("busy", "memory", "profile_busy", "profile_memory")),
            "invalid throughput, loss or GPU statistics",
        )

    show = [
        "# LaLand-V2 development results",
        "",
        "[Next training round](NEXT-ROUND.md) · [Experiment protocol](../../PLAN.md) · [Dated updates](STATUS.md) · [Paper draft](../../paper/icml2027/main.pdf)",
        "",
        f"**{complete} of 38 screens have verified endpoints.** The [six objective runs](objective/README.md) chose the training loss. The table includes the other {len(rows)} completed variants. Each used eight H100s, seed 42, 512 updates and 268,435,456 positions. Their combined scheduler bill including the six objective runs was {bill:.2f} H100-hours. Pilot, additional evaluation, active and queued jobs are excluded.",
        "",
        "## Which results lead at equal positions?",
        "",
        "| Measurement | Best observed development value |",
        "|---|---|",
        "| Lowest causal 16K NLL | " + top(lambda r: r["nll"], lambda v: f"{v:.4f}") + " |",
        "| Most exact linked answers | "
        + top(lambda r: -r["correct"], lambda v: f"{-v}/512")
        + " |",
        "| Highest net single-key recovery | "
        + top(lambda r: -net(r), lambda v: f"{-v}/40")
        + " |",
        "| Highest measured training rate | "
        + top(lambda r: -r["rate"], lambda v: f"{-v:,.0f} positions/s")
        + " |",
        "",
        "These leaders use one training seed. The [nomination rule](../../experiments/icml2027/nomination/README.md) uses a complete roster, qualified profiles and separate classes for single-pass and repeated state updates. A positive 4K minus 16K NLL means the longer prefix helped on the same suffix. Single-key net subtracts exact recoveries after removing evidence. The two languages each have 20 trials.",
        "",
        f"Only {improved} of {len(rows)} variants had lower loss at 16K than at 4K. This counts the direction of the change on the same last 256 tokens of each document. Small differences can arise from sampling variation. Longer prefixes and retrieval accuracy measure different capabilities.",
        "",
        f"On the eight-board telemetry for updates 21–120, **{steady} of {len(rows)}** variants averaged above 90% on both GPU busy time and board memory. Across the entire recorded jobs, including startup, validation and saves, **{target} of {len(rows)}** met both targets. Busy time counts running kernels. See the [matrix throughput and memory table](screens/README.md) for the cost of each design.",
        "",
        "## Published 16K screens",
        "",
        "| Screen | 16K NLL ↓ | 4K − 16K ↑ | Linked exact / 512 | Net EN / ZH | Profile positions/s | H100-hours |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        name = r["name"].removesuffix("-s42").replace("-", " ", 1)
        show.append(
            f"| [{name}]({r['link']}) | {r['nll']:.4f} | {benefit(r):+.6f} | {r['correct']} | {r['net'][0]} / {r['net'][1]} | {r['rate']:,.0f} | {r['bill']:.3f} |"
        )
    if slots:
        show.extend(
            ["", "No completed endpoint is listed yet for screens " + ", ".join(slots) + "."]
        )
    show.extend(
        [
            "",
            "## Interpreting the evidence",
            "",
            "The [original pilot](phase-a/README.md#end-of-the-original-16k-curriculum) stopped at its 16K gate. The new comparisons separate [page lookup](screens/CONDITIONAL.md), [prefix order](screens/CONTEXT.md), [state updates](screens/STATE.md), [token decoding](screens/DECODER.md) and [the H/L stack](screens/STACK.md). See the [full screen table](screens/README.md) for the linked task breakdown, activity and memory.",
            "",
            "The [hardware and budget report](qualification/README.md) distinguishes synthetic checks from model evidence. None of these 16K screens establishes 524K performance or superiority over an external model.",
            "",
            "Regenerate from the repository root with `python scripts/icml2027-progress.py`. Add `--check` for a read-only consistency check.",
            "",
        ]
    )
    return "\n".join(show)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    text = render(ROOT)
    out = ROOT / "LATEST.md"
    if args.check:
        check(out.read_text() == text, "stale public screen digest")
    else:
        out.write_text(text)
