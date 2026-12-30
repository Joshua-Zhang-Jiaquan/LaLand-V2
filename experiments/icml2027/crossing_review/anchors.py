"""Recompute logged screen clock anchors without setting a continuation target."""

from argparse import ArgumentParser
from pathlib import Path
from statistics import median
import json
import sys

from .live import paired
from .observation import _decode, observe, require, sha

ROOT = Path(__file__).resolve().parents[3]
SCREENS = ROOT / "results/icml2027/screens"
METRICS = ("ordinary", "evaluation", "save", "final")


def canonical(obj):
    return (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def timing(hours):
    """Recalculate the four historical estimators in trainer H100-hours."""
    require(len(hours) == 512 and all(a < b for a, b in zip(hours, hours[1:])), "invalid screen")
    differences = {s: hours[s - 1] - hours[s - 2] for s in range(2, 513)}
    ordinary = median(v for s, v in differences.items() if 21 <= s < 512 and s % 128 not in (0, 1))

    def extra(*steps):
        return max(0.0, median(differences[k] for k in steps) - ordinary)

    regular = extra(256, 384)
    return dict(
        ordinary=ordinary,
        evaluation=regular,
        save=extra(129, 257, 385),
        final=max(regular, extra(512)),
    )


def context(name):
    require(
        type(name) is str
        and name.startswith("s")
        and name.endswith("-s42")
        and name[1:3].isdecimal()
        and 7 <= int(name[1:3]) <= 38
        and "/" not in name
        and ".." not in name,
        "not a component screen",
    )
    f = SCREENS / (name + ".json")
    require(f.resolve() == f and f.is_file(), "missing published result")
    buf = f.read_bytes()
    report = _decode(buf)
    require(
        report["status"] == "complete"
        and report["step"] == 512
        and report["split"] == "development"
        and report["receipt"]["id"] == name
        and report["world"] == 8
        and report["seed"] == 42,
        "wrong published screen",
    )
    t = _decode((SCREENS / "teacher-clock.json").read_bytes())
    prep = 0.0
    if name in t["student_reports"]:
        require(
            sha(buf) == t["student_reports"][name] and t["includes_student_forward"] is False,
            "changed teacher preparation",
        )
        prep = t["teacher_hours"]
    return dict(
        name=name,
        decoder=report["recipe"]["architecture"]["decoder"],
        report=sha(buf),
        exit_hours=report["trainer_gpu_hours"],
        teacher_hours=prep,
        checkpoint=report["checkpoint"],
    )


def collect(private, preview):
    require(
        preview["split"] == "development"
        and preview["selection_ready"] is False
        and preview["matched_cost"] is False,
        "unexpected preview",
    )
    out = []
    for summary in sorted(preview["results"], key=lambda v: v["name"]):
        if not summary["qualified"]:
            continue
        name = summary["name"]
        meta = context(name)
        folder = private / "results" / name
        sample = observe(*paired(folder), summary)
        observed = timing(sample["hours"])
        rate = summary["rate_estimates"]
        require(
            meta["checkpoint"] == summary["checkpoint"]
            and meta["teacher_hours"] == summary["prep"]
            and meta["exit_hours"] == sample["exit_hours"]
            and all(rate[k] == observed[k] for k in METRICS),
            "unreconciled screen clock",
        )
        out.append(
            dict(
                **meta,
                estimates=observed,
                training_sha256=summary["training_sha256"],
                costs_sha256=summary["costs_sha256"],
            )
        )
    return build(out)


def build(rows):
    require(rows and [r["name"] for r in rows] == sorted({r["name"] for r in rows}), "invalid rows")
    for row in rows:
        header = context(row["name"])
        require(
            row
            == dict(
                **header,
                estimates=row["estimates"],
                training_sha256=row["training_sha256"],
                costs_sha256=row["costs_sha256"],
            ),
            "changed screen identity",
        )
        require(
            all(
                type(h) is str and len(h) == 64 and set(h) <= set("0123456789abcdef")
                for h in (row["training_sha256"], row["costs_sha256"])
            ),
            "invalid prefix receipt",
        )
        v = row["estimates"]
        require(
            set(v) == set(METRICS)
            and all(type(n) in (float, int) and 0 <= n < row["exit_hours"] for n in v.values())
            and v["ordinary"] > 0
            and v["final"] >= v["evaluation"],
            "invalid forecast components",
        )
    medians = {}
    for decoder in ("ar", "diffusion"):
        group = [r for r in rows if r["decoder"] == decoder]
        if group:
            medians[decoder] = dict(
                count=len(group),
                **{m: median(r["estimates"][m] * (3600 / 8) for r in group) for m in METRICS},
            )
    require(sum(m["count"] for m in medians.values()) == len(rows), "unknown decoder")
    return dict(
        scope="development_step_512",
        matched_cost=False,
        selection_ready=False,
        estimates_unit="H100_hours",
        median_wall_seconds=medians,
        rows=rows,
    )


def main():
    cli = ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preview", type=Path)
    mode.add_argument("--verify", type=Path)
    cli.add_argument("--private", type=Path)
    cli.add_argument("--sha256")
    a = cli.parse_args()
    if a.preview:
        require(a.private and not a.sha256, "need paired logs")
        panel = collect(a.private, _decode(a.preview.read_bytes())["preview"])
        sys.stdout.buffer.write(canonical(panel))
    else:
        buf = a.verify.read_bytes()
        require(not a.private and sha(buf) == a.sha256, "wrong timing report")
        panel = build(_decode(buf)["rows"])
        require(canonical(panel) == buf, "changed timing summary")
        print(json.dumps(panel["median_wall_seconds"], sort_keys=True))


if __name__ == "__main__":
    main()
