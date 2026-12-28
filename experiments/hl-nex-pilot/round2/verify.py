"""Check profile limits, replay order and native checkpoint integrity."""

import sys, json, math
from pathlib import Path
from laland.hl_checkpoint import verify, publish
from laland.hl_config import digest


def check(x, msg):
    if not x:
        raise ValueError(msg)


def rows(folder, count):
    rec = [json.loads(s) for s in (folder / "train.jsonl").read_text().splitlines()]
    check(len(rec) == count, "missing updates")
    for step, r in enumerate(rec, 955):
        check(
            r["step"] == step and r["positions"] == 524288 and r["total"] == step * 524288, "step"
        )
        check(0 < r["active_targets"] <= 524288 and 0 < r["ce"] < math.inf, "loss")
        check(r["peak_reserved"] <= 70 * 2**30 and r["peak_board_estimate"] <= 73 * 2**30, "memory")
    return rec


def validate(path, phase, reference):
    n = {"probe": 2, "profile": 120, "train": 296}[phase]
    rec = rows(path, n)
    if path != reference:
        base = rows(reference, n)
        for x, y in zip(rec, base, strict=True):
            check(
                all(x[k] == y[k] for k in ("step", "active_targets", "lr_L", "sources", "padding")),
                "schedule mismatch",
            )
    out = dict(
        updates=n,
        peak_reserved_gib=max(x["peak_reserved"] for x in rec) / 2**30,
        peak_board_gib=max(x["peak_board_estimate"] for x in rec) / 2**30,
        hours=sum(x["wall_seconds"] for x in rec) * 8 / 3600,
    )
    if phase == "train":
        manifest = verify(path / "step-00001250", training=True)
        check(manifest["step"] == 1250 and manifest["run"]["branch"] == 954, "wrong endpoint")
        out.update(checkpoint=digest(manifest), ce=manifest["validation"])
    publish(path / "summary.json", out)
    print(out)


if __name__ == "__main__":
    validate(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
