"""Offline schedule and quota auditor for the proposed LaLanD / Nex-N3 run.

Python 3.9+, no external packages. No network access, corpus fetch or GPU work.
Run next to recipe.json. Optional inventory columns:
config_name,usable_tokens (tokenized, cleaned, train-only). An optional realized
ledger uses stage,config_name,inputs,loss_tokens. Inputs include prompt and
control positions but exclude padding. The ledger counts AR CE labels only.
"""

import argparse
import csv
import json
import math
import random
from collections import Counter
from pathlib import Path


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def curve(spec, i, n):
    a, b, w = spec["start_or_peak"], spec["final"], spec["warmup_updates"]
    if i <= 0:
        return 0.0
    if i <= w:
        return a * i / w
    x = (i - max(w, 1)) / max(1, n - max(w, 1))
    return b + 0.5 * (a - b) * (1 + math.cos(math.pi * x))


def allocate(config, cap, variant="full"):
    t = config["training"]
    cadence = t["auxiliary_sample_stride_in_eligible_blocks"]
    for s in t["schedule"]:
        lengths = []
        for ln, n in s["updates_by_sequence_length"].items():
            length = int(ln)
            if cap == 65536:
                length = min(length, cap)
            elif cap == 131072 and length > cap:
                length = cap
            elif cap == 524288 and length == 1048576:
                length = 131072
            lengths.extend([length] * n)
        random.Random(t["seed"] + s["first_update"]).shuffle(lengths)
        for k, ln in enumerate(lengths, 1):
            bs = s["global_input_tokens_per_update"]
            count, rem = divmod(bs, ln)
            check(rem == 0, "Non-integral sequence count")
            linked = t["linked_sequence_fraction_of_windows_by_length"][str(ln)] * count
            check(int(linked) == linked, "Non-integral number of linked windows")
            freeze = s["freeze_backbone_steps"]
            core = curve(s["backbone_lr"], k - freeze, s["updates"] - freeze)
            if variant == "baseline":
                # No planner to warm up. Keep causal learning live for the entire stage.
                freeze = 0
                if s["id"] == "B":
                    core = curve(dict(s["backbone_lr"], warmup_updates=0), k, s["updates"])

            head = curve(s["head_lr"], k, s["updates"])
            baseline = variant == "baseline"
            if baseline:
                head = 0.0
            yield dict(
                step=s["first_update"] + k - 1,
                stage=s["id"],
                local_step=k,
                context=ln,
                streams=count,
                linked_streams=int(linked),
                inputs=bs,
                backbone_lr=f"{core:.10g}",
                head_lr=f"{head:.10g}",
                backbone_frozen=int(k <= freeze),
                auxiliary_block_stride=0 if baseline else cadence.get(s["id"], 0),
                teacher_source=(
                    "off"
                    if baseline or s["id"] == "A"
                    else "same_scan"
                    if k <= freeze
                    else "frozen_A_to_27"
                ),
            )


def table(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        it = iter(rows)
        r = next(it)
        w = csv.DictWriter(f, fieldnames=list(r))
        w.writeheader()
        w.writerow(r)
        w.writerows(it)


def verify(config):
    t = config["training"]
    check(sum(t["data"]["mix_percent"].values()) == 100, "Source share mismatch")
    q = t["data"]["quota_tokens"]
    check(sum(q.values()) == t["input_tokens"] and len(q) == 11, "Whole-run quotas")
    check("code_repo_list" not in q, "Code metadata has no quota")
    total = Counter()
    last = 0
    for s in t["schedule"]:
        check(
            s["first_update"] == last + 1 and s["last_update"] == last + s["updates"], "Step range"
        )
        last = s["last_update"]
        check(sum(s["updates_by_sequence_length"].values()) == s["updates"], "Length counts")
        check(
            s["updates"] * s["global_input_tokens_per_update"]
            == s["input_tokens"]
            == sum(s["quota_tokens"].values()),
            "Stage targets",
        )
        check(min(s["quota_tokens"].values()) >= 0, "Negative quota")
        total.update(s["quota_tokens"])
    check(dict(total) == q and last == t["updates"], "Stage-to-run sums")
    for k, n in q.items():
        check(abs(n - t["input_tokens"] * t["data"]["mix_percent"][k] / 100) < 1, "Rounding")
    for name in ("parameters", "stream_bytes"):
        if config.get("size") == "pilot":
            continue
        x = config[name]
        check(sum(v for k, v in x.items() if k != "total") == x["total"], name)


def quota_rows(t):
    for key, n in t["data"]["quota_tokens"].items():
        yield dict(
            config_name=key,
            percent=t["data"]["mix_percent"][key],
            target_inputs=n,
            **{s["id"] + "_inputs": s["quota_tokens"][key] for s in t["schedule"]},
        )


def scan_inventory(path, t):
    q = t["data"]["quota_tokens"]
    found = Counter()
    with path.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            k = r["config_name"]
            check(k in q, "Unknown config " + k)
            n = int(r["usable_tokens"])
            check(n >= 0, "Negative usable token count")
            found[k] += n
    low = {k: v - found[k] for k, v in q.items() if found[k] < v}
    print("Inventory deficits under no-reuse assumption", low)
    check(not low, "Insufficient post-filter positions. Review deficits before training.")
    print("Volume check only. Validate lengths, loss boundaries and linked examples separately.")


def scan_realized(path, t):
    target = {(s["id"], k): n for s in t["schedule"] for k, n in s["quota_tokens"].items()}
    seen = Counter()
    active = Counter()
    with path.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            key = r["stage"], r["config_name"]
            check(key in target, "Unknown stage or source")
            x, y = int(r["inputs"]), int(r["loss_tokens"])
            check(0 <= y <= x, "Bad loss mask total")
            seen[key] += x
            active[key] += y
    print("Realized inputs", sum(seen.values()), "AR labels", sum(active.values()))
    gaps = {
        key: seen[key] - n
        for key, n in target.items()
        if abs(seen[key] - n) > max(1, n * 0.001) or (n == 0 and seen[key])
    }
    print("Stage/source cells outside 0.1% tolerance", gaps)
    check(not gaps and sum(seen.values()) == t["input_tokens"], "Check packing or source balance")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path(__file__).with_name("recipe.json"))
    cli.add_argument("--out", type=Path, default=Path("n3_run"))
    cli.add_argument(
        "--cap",
        type=int,
        choices=[65536, 131072, 524288, 1048576],
        default=1048576,
        help="planned maximum context, no automatic gate decision",
    )
    cli.add_argument("--inventory", type=Path)
    cli.add_argument("--realized", type=Path)
    args = cli.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    t = cfg["training"]
    verify(cfg)
    if args.inventory:
        scan_inventory(args.inventory, t)
    if args.realized:
        scan_realized(args.realized, t)
    args.out.mkdir(exist_ok=True, parents=True)
    table(args.out / "NexN3_30B_mix.csv", quota_rows(t))
    rows = list(allocate(cfg, args.cap))
    check(
        len(rows) == t["updates"] and all(i == r["step"] for i, r in enumerate(rows, 1)), "Updates"
    )
    check(max(r["context"] for r in rows) <= args.cap, "Maximum context")
    check(all(r["inputs"] == r["streams"] * r["context"] for r in rows), "Window packing")
    n = sum(r["inputs"] for r in rows)
    check(n == t["input_tokens"], "Token count")
    per = Counter()
    streams = Counter()
    linked = Counter()
    for r in rows:
        pair = (r["stage"], r["context"])
        per[pair] += 1
        streams[pair] += r["streams"]
        linked[pair] += r["linked_streams"]
    table(args.out / "updates.csv", rows)
    table(
        args.out / "lengths.csv",
        (
            dict(
                stage=a,
                context=b,
                updates=per[a, b],
                windows=streams[a, b],
                linked_windows=linked[a, b],
                inputs=b * streams[a, b],
                linked_inputs=b * linked[a, b],
            )
            for a, b in sorted(per)
        ),
    )
    linked_n = sum(b * linked[a, b] for a, b in per)
    teacher_n = sum(r["inputs"] for r in rows if r["teacher_source"] == "frozen_A_to_27")
    check(teacher_n == 10601103360, "Frozen teacher inputs")
    if args.cap == 1048576:
        check(linked_n == 3256877056 and streams["E", 1048576] == 244, "Expected 1M budget")
    print(
        "Verified", len(rows), "updates |", n, "student input tokens |", linked_n, "linked inputs"
    )
    print(
        "1M streams",
        streams["E", 1048576],
        "| Additional teacher positions through layer 27",
        teacher_n,
    )
    print("Dry run only. Freeze a dataset revision and tokenizer before materializing data.")


if __name__ == "__main__":
    main()
