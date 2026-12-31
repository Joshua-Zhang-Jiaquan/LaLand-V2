"""Render the latest independently authenticated post-interruption receipt inventory."""

from hashlib import sha256
from pathlib import Path
from math import fsum, isclose
import json
import argparse

from . import ARMS, STEP, BATCH, TOKENS, check


def describe(x, name, pin):
    cuts = x["through"]
    check(
        x["after"] == STEP
        and x["split"] == "development"
        and set(x["readers"]) == set(ARMS) == set(cuts),
        "bad inventory",
    )
    count = size = 0
    moments = []
    latest = []
    for arm in ARMS:
        progress = x["readers"][arm]
        check(
            progress
            and [q["receipt"]["step"] for q in progress]
            == list(range(STEP + 128, cuts[arm] + 1, 128)),
            "wrong sequence",
        )
        for item in progress:
            t = item["receipt"]
            check(
                t["arm"] == arm
                and t["positions"] == TOKENS + BATCH * (t["step"] - STEP)
                and t["size"] > 0
                and len(t["sha256"]) == 64
                and t["nll"] > 0
                and item["seconds"] > 0
                and isclose(
                    item["seconds"] / 450, item["optimizer_hours"], rel_tol=1e-12
                )
                and isclose(
                    item["positions_per_second"] * item["seconds"],
                    128 * BATCH,
                    rel_tol=1e-12,
                ),
                "broken row",
            )
            size += t["size"]
            count += 1
            moments.append(item["optimizer_hours"])
        last = progress[-1]
        t = last["receipt"]
        check(t["step"] == cuts[arm], "stop")
        latest.append(
            f"| {arm} | {t['step']:,} | {t['positions']:,} | {t['nll']:.5f} | {last['positions_per_second']:,.0f} | {fsum(q['optimizer_hours'] for q in progress):.4f} |"
        )
    check(
        count * 128 == x["updates_saved"]
        and isclose(fsum(moments), x["optimizer_hours_saved"], rel_tol=1e-12),
        "totals",
    )
    tail = min(cuts["F1"], cuts["F2"])
    check(
        set(x["pairs"]) == set(str(n) for n in range(STEP + 128, tail + 1, 128)),
        "missing matched observations",
    )
    lines = [
        "# Verified checkpoints after the interruption",
        "",
        f"[Aggregate with SHA-256 records]({name}) · [Earlier inventory](RECOVERY.md) · [Four-way matched results](../cycle_four_findings/EVIDENCE.md)",
        "",
        f"Two passes agree on **{count} checkpoint records**, {size:,} bytes, {count*128:,} updates and {fsum(moments):.4f} saved optimizer H100-hours. Each update is counted once from step {STEP+1:,}. At each save we checked the binary SHA-256. Replays rehash retained files. When automatic rotation removes a binary, the replay compares its earlier observation with the current sidecar, size record and development report. Historical receipts do not restore model weights. The totals here exclude every earlier attempt. Eligibility still requires successful closure and the independent training review.",
        "",
        "| Reader | Saved step | Positions | 16K development NLL | Positions/s over last 128 | Saved optimizer H100-hours |",
        "|---|---:|---:|---:|---:|---:|",
        *latest,
        "",
        f"The most recent common checkpoint here is {min(cuts.values()):,}. Compare rows at matching steps. These development scores measure up to 16K even during 65K training. They cannot show an advantage from 65K context.",
        "",
        "## Matched flat readers",
        "",
        "Each entry gives the paired mean difference in nats per target and a 95% interval. The lead is F1 minus F2. Context gain is the 4K loss minus 16K loss. The last column measures F2's additional context gain over F1. All rows reuse 256 development documents. The 10,000 paired draws use seed 42 and preserve four equal domain weights. Avoid treating successive checkpoints as independent replications.",
        "",
        "| Step | F2 lead | F2 context gain | Difference in context gain |",
        "|---|---:|---:|---:|",
    ]
    for step in sorted(x["pairs"], key=int):
        vals = x["pairs"][step]

        def format_effect(k):
            val = vals[k]
            a, b = val["ci95"]
            check(a <= b, "interval")
            return f"{val['mean']:+.5f} [{a:+.5f}, {b:+.5f}]"

        lines.append(
            f"| {int(step):,} | "
            + " | ".join(
                format_effect(k) for k in ("F2_vs_F1", "F2_context", "F2_vs_F1_context")
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## Verify",
            "",
            "Run the original packet audit with the [recovery procedure](RECOVERY.md). Point `RECEIPTS` to the private per-checkpoint observations from the time of each save. Regenerate the table with the pinned aggregate.",
            "",
            "```sh",
            'python -B -m restart_audit.payloads --root "$CYCLE_FOUR" --through '
            + " ".join(str(cuts[a]) for a in ARMS)
            + ' --receipts "$RECEIPTS" | cmp - restart_audit/'
            + name,
            f"python -BS -m restart_audit.inventory {name} {pin} | cmp - restart_audit/CONTINUATION.md",
            "```",
        ]
    )
    return "\n".join(lines)


def main():
    s = argparse.ArgumentParser(allow_abbrev=False)
    s.add_argument("name")
    s.add_argument("pin")
    args = s.parse_args()
    check(Path(args.name).name == args.name and args.name.endswith(".json"), "path")
    data = (Path(__file__).parent / args.name).read_bytes()
    check(sha256(data).hexdigest() == args.pin, "input mismatch")
    print(describe(json.loads(data), args.name, args.pin))


if __name__ == "__main__":
    main()
