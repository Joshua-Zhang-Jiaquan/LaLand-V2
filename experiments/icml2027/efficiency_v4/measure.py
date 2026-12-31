"""Reconstruct profiles from credited update records and independent GPU samples."""

import csv
import json
import math
from bisect import bisect_left
from datetime import datetime, timezone
from itertools import islice
from statistics import fmean

from .cost import CARDS, ROLES, STAGES, check, project


def _gpu(folder, intervals):
    """Approximate training-only sensor windows, excluding every evaluation step."""
    ends = [t for _, t in intervals]
    check(ends == sorted(set(ends)), "ambiguous clock order")
    samples = []
    for path in sorted(folder.glob("???/gpu.csv")):
        with path.open(newline="") as stream:
            reader = csv.reader(stream, skipinitialspace=True)
            while group := list(islice(reader, CARDS)):
                t = datetime.strptime(group[0][0], "%Y/%m/%d %H:%M:%S.%f")
                epoch = t.replace(tzinfo=timezone.utc).timestamp()
                i = bisect_left(ends, epoch)
                if i == len(ends):
                    break
                if epoch < intervals[i][0]:
                    continue
                check([int(row[1]) for row in group] == list(range(CARDS)), "partial GPU sample")
                for _, _, busy, used, total, watts in group:
                    b, u, m, p = map(float, (busy, used, total, watts))
                    check(0 <= b <= 100 and 0 < u <= m and 0 < p < 2000, "bad GPU sample")
                    samples.append((b / 100, u / 1024, u / m, p))
    check(samples, "missing aligned eight-card telemetry")
    busy, gib, fraction, power = zip(*samples)
    return dict(
        snapshots=len(samples) // CARDS,
        mean_busy=fmean(busy),
        mean_used_gib=fmean(gib),
        peak_used_gib=max(gib),
        mean_fraction=fmean(fraction),
        mean_watts=fmean(power),
    )


def _profile(out, ledger, stage, rows, events):
    width = stage.width
    sample = rows[20:120]
    rate = width * stage.batch * 100 / math.fsum(r["seconds"] for r in sample)
    rec = json.loads((out / f"profile-{width}.json").read_text())
    check(
        (rec["first"], rec["last"], rec["warmup"], rec["measured"], rec["width"])
        == (stage.start + 20, stage.start + 119, 20, 100, width)
        and math.isclose(rate, rec["training_throughput"], rel_tol=1e-9)
        and math.isclose(
            fmean(r["mean_board_fraction"] for r in sample), rec["mean_board_fraction"]
        )
        and max(r["board_gib"] for r in sample) == rec["peak_board_gib"],
        "profile disagreement",
    )
    windows = []
    for row in sample:
        if "dev" in row:
            continue
        end = events[row["step"]]["epoch"]
        windows.append((end - row["seconds"], end))
    return dict(
        credited_updates=len(rows),
        credited_hours=math.fsum(r["seconds"] for r in rows) * CARDS / 3600,
        profile_positions_per_second=rate,
        peak_board_gib=max(r["board_gib"] for r in sample),
        mean_board_fraction=fmean(r["mean_board_fraction"] for r in sample),
        sensor=_gpu(ledger, windows),
    )


def read_role(root, role, through):
    rid = f"iterative-v4-{role.lower()}-s42"
    out, ledger = root / "results" / rid, root / "ledger" / rid
    run = json.loads((out / "run.json").read_text())
    pin = json.loads((out / f"step-{through:06d}.json").read_text())
    cfg = run["recipe"]
    arch = cfg["architecture"]
    check(
        cfg["arm"] == role
        and cfg["id"] == rid
        and cfg["cycle"] == 4
        and arch["hierarchy"] is role.startswith("H")
        and arch["rounds"] == int(role[1])
        and run["seed"] == 42
        and run["world"] == CARDS
        and (run["params"], run["trainable"]) == (200_693_283, 200_526_883)
        and pin["step"] == through
        and all(pin[k] == run[k] for k in ("source", "release_sha256", "recipe", "world", "seed")),
        "wrong role or release",
    )
    with (out / "training.jsonl").open() as stream:
        rows = [json.loads(line) for line in islice(stream, through)]
    check(len(rows) == through, "incomplete credited steps")
    events = {}
    with (out / "cost.jsonl").open() as stream:
        for line in stream:
            e = json.loads(line)
            if e["event"] == "update":
                # Restored or discarded attempts may have reused this step number.
                step = e["step"]
                if 1 <= step <= through and abs(e["hours"] - rows[step - 1]["hours"]) < 1e-5:
                    check(step not in events, "duplicate credited clock")
                    events[step] = e
                    if step == through:
                        break
    check(len(events) == through, "incomplete credited clocks")
    stages = {}
    tokens = 0
    for i, stage in enumerate(STAGES):
        if through < stage.start:
            break
        part = rows[stage.start - 1 : stage.end]
        check(len(part) >= 120, "unfinished length profile")
        for step, r in enumerate(part, stage.start):
            w, b = (15936, 16) if step == 8834 else (stage.width, stage.batch)
            tokens += w * b
            check(
                (r["step"], r["stage"], r["width"], r["batch"], r["tokens"])
                == (step, i, w, b, tokens)
                and 0 < r["seconds"] < math.inf
                and math.isclose(r["seconds"] * r["throughput"], w * b, rel_tol=1e-6)
                and math.isfinite(r["objective"])
                and math.isfinite(r["grad"])
                and 0 < r["mean_board_fraction"] <= r["peak_board_fraction"] < 0.99
                and 0 < r["board_gib"] < math.inf
                and 0 < r["hours"] < math.inf
                and (step == 1 or r["hours"] > rows[step - 2]["hours"]),
                f"invalid credited update {step}",
            )
        stages[stage.width] = _profile(out, ledger, stage, part, events)
    credited = math.fsum(s["credited_hours"] for s in stages.values())
    check(
        pin["tokens"] == tokens and credited <= pin["hours"] == rows[-1]["hours"] < math.inf,
        "invalid endpoint clock",
    )
    return dict(
        source=run["source"],
        release=run["release_sha256"],
        positions=tokens,
        credited_hours=credited,
        trainer_hours=pin["hours"],
        stages=stages,
    )


def report(root, through, **kwargs):
    check(120 <= through <= STAGES[-1].end, "outside curriculum")
    roles = {role: read_role(root, role, through) for role in ROLES}
    check(len({(r["source"], r["release"]) for r in roles.values()}) == 1, "mixed releases")
    return dict(
        through=through,
        measured=roles,
        update_time_ratio={
            family: roles[family + "2"]["credited_hours"] / roles[family + "1"]["credited_hours"]
            for family in ("F", "H")
        },
        sensitivity=project(roles, through, **kwargs),
    )
