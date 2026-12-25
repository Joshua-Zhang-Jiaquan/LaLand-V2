"""Refuse incomplete or unpaired FP8 screens. Write only aggregate metrics."""

import json
import math
import sys
from pathlib import Path
from statistics import mean


def check(value, what):
    if not value:
        raise ValueError(what)


def read(path):
    return json.loads(path.read_text())


def summarize(root):
    arms = {}
    results = {}
    for name in ("bf16", "fp8"):
        path = root / name
        meta = read(path / "arm.json")
        rows = [json.loads(line) for line in (path / "updates.jsonl").read_text().splitlines()]
        scores = read(path / "dev.json")
        check(
            meta.pop("mode") == name and meta["steps"] == len(rows) == 24 and meta["warmup"] == 4,
            "incorrect screen",
        )
        check(
            meta["start"] == 1250
            and set(scores) == {"english", "chinese", "math", "qa"}
            and all(0 < v < math.inf for v in scores.values()),
            "incorrect evaluation",
        )
        check([r["step"] for r in rows] == list(range(1251, 1275)), "nonconsecutive updates")
        for r in rows:
            check(
                0 < r["seconds"] < math.inf
                and 0 < r["ce"] < math.inf
                and r["positions"] == 524288
                and 0 < r["active_targets"] <= r["positions"]
                and sum(r["sources"].values()) == r["positions"],
                "bad metrics",
            )
            check(
                0 < r["allocated_GiB"] <= r["reserved_GiB"] <= r["board_GiB"] <= 73, "memory limit"
            )
            check(all(math.isfinite(g) for g in r["grad"].values()), "invalid gradients")
            for k in ("forward", "backward"):
                check(
                    (r["kernels"].get(k, 0) > 0) == (name == "fp8"),
                    "missing or unexpected FP8 kernels",
                )
        timed = rows[meta["warmup"] :]
        results[name] = dict(
            dev_ce=scores,
            macro_ce=mean(scores.values()),
            train_ce=mean(r["ce"] for r in rows),
            positions_per_second=sum(r["positions"] for r in timed)
            / sum(r["seconds"] for r in timed),
            peak_allocated_GiB=max(r["allocated_GiB"] for r in rows),
            peak_reserved_GiB=max(r["reserved_GiB"] for r in rows),
            peak_board_GiB=max(r["board_GiB"] for r in rows),
            fp8_forward_calls=sum(r["kernels"].get("forward", 0) for r in rows),
            fp8_backward_calls=sum(r["kernels"].get("backward", 0) for r in rows),
        )
        arms[name] = (meta, rows)
    base, brows = arms["bf16"]
    candidate, frows = arms["fp8"]
    check(base == candidate, "different input or recipe")
    for b, f in zip(brows, frows, strict=True):
        check(
            all(
                b[k] == f[k]
                for k in ("step", "lr_L", "lr_H", "positions", "sources", "active_targets")
            ),
            "unpaired updates",
        )
    bf, fp = results["bf16"], results["fp8"]
    return dict(
        start=1250,
        end=1274,
        updates_per_arm=24,
        warmup=4,
        positions_per_arm=24 * 524288,
        results=results,
        throughput_ratio=fp["positions_per_second"] / bf["positions_per_second"],
        dev_ce_delta=fp["macro_ce"] - bf["macro_ce"],
        peak_board_delta_GiB=fp["peak_board_GiB"] - bf["peak_board_GiB"],
        max_abs_train_ce_delta=max(
            abs(b["ce"] - f["ce"]) for b, f in zip(brows, frows, strict=True)
        ),
    )


if __name__ == "__main__":
    print(json.dumps(summarize(Path(sys.argv[1])), indent=2, allow_nan=False))
