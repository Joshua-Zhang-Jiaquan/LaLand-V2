"""Render an externally witnessed report. Never read individual histories."""

from argparse import ArgumentParser
from math import isclose, isfinite, log
from pathlib import Path

from restart_audit import check, file_hash, read

HERE = Path(__file__).resolve().parent
VIEWS = ("intact", "truncated", "exchanged")
LABELS = {
    "buffer": "Near",
    "cap": "Cap alone",
    "proposal": "Component floor",
    "line": "Matched line",
    "truncated": "Shortened index",
    "exchanged": "Exchanged prefix",
    "uncapped": "Uncapped posterior",
}


def verify(row):
    dev = row["panel"] == "constructed_development"
    check(
        row["panel"] in ("constructed_development", "scheduled_training")
        and row["step"] == (11650 if dev else 11394)
        and row["arm"] == "F2"
        and row["seed"] == 42
        and row["eligible_for_selection"] is False
        and row["design"]
        == file_hash(HERE / "DESIGN.md")
        == "2f0ce23d767d1004e7221f61f98164265da5b25fbb30bbc2c06335dd45541d65"
        and row["code"]
        == {p: file_hash(HERE / p) for p in ("reader.py", "analysis.py", "run.py")},
        "different design or implementation",
    )
    old = read(
        HERE.parent / "mass_floor" / ("development.json" if dev else "training.json"),
        row["previous"],
    )
    check(
        old["ordered"] == row["ordered"] and old["panel"] == row["panel"],
        "different parent panel",
    )
    p = old["results"]["short"] if dev else old["results"]["11394"]["neural65"]
    t = row["results"]
    n = 20 if dev else 36
    levels = t["levels"]
    check(
        t["pairs"] == n
        and t["targets"] == 512 * n
        and set(t["contrasts"]) == set(LABELS)
        and set(levels)
        == {"buffer", "cap", "proposal", "line", "uncapped", "projected"},
        "bad panel",
    )
    for name, views in levels.items():
        check(set(views) == set(VIEWS), "missing view")
        for view, z in views.items():
            check(
                isfinite(z["nll"])
                and z["nll"] >= 0
                and isfinite(z["worst"])
                and z["worst"] >= 0
                and type(z["above"]) is int
                and 0 <= z["above"] <= 2 * n,
                "bad losses",
            )
            if name != "uncapped":
                check(
                    z["above"] == 0 and z["worst"] <= log(2) / 4 + 1e-9, "unsafe span"
                )
            if name in ("projected", "line"):
                check(
                    0 <= z["bounded"] <= z["constraints"] <= 4 * z["bounded"]
                    and z["bounded"] + z["stops"] <= 512 * n
                    and z["stops"] >= 0,
                    "inconsistent constraint counts",
                )
            else:
                check(
                    abs(z["nll"] - p["levels"][name][view]["mean"]) < 1e-11
                    and abs(z["worst"] - p["risk"][name][view]["max_interval"]) < 1e-11
                    and z["above"] == p["risk"][name][view]["intervals_above_cap"],
                    "different comparison",
                )
    flags = {}
    radius = t["simultaneous_radius"]
    check(0 <= radius < 1e5, "invalid band radius")
    for k, v in t["contrasts"].items():
        ref = levels["projected"][k] if k in VIEWS else levels[k]["intact"]
        delta = ref["nll"] - levels["projected"]["intact"]["nll"]
        check(
            abs(delta - v["mean"]) < 1e-11
            and v["positive"] + v["negative"] + v["ties"] == n
            and v["removed"] == min(3, v["positive"])
            and v["ci95"][0] <= v["ci95"][1],
            "invalid contrast",
        )
        if k != "uncapped":
            check(
                all(
                    isclose(y, delta + x, abs_tol=1e-11)
                    for y, x in zip(v["band"], (-radius, radius), strict=True)
                ),
                "bad band",
            )
            flags[k] = v["band"][0] > 0
    check(
        t["criteria"]
        == (
            dict(
                joint=all(flags.values()),
                distant=flags["truncated"] and flags["exchanged"],
            )
            if dev
            else None
        ),
        "changed decision",
    )
    return t, dev


def pair(limits):
    return " to ".join(f"{x:+.7f}" for x in limits)


def render(row):
    t, dev = verify(row)
    print("# Projecting sparse weights at F2 step " + f"{row['step']:,}\n")
    print(
        "The [registered comparison](DESIGN.md) uses "
        + (
            "a 4K neural input on 262K development histories."
            if dev
            else "a 65K neural input on 131K training histories. This rehearsal is descriptive. The shortened index is identical to the near index."
        )
    )
    print(
        "\nPositive values favor the projection over the comparison in nats per target. Each pair contains two recipients. The last column removes up to three largest positive pair effects. The uncapped posterior is a descriptive reference outside the simultaneous family.\n"
    )
    print(
        "| Comparison | Mean | 95% interval | Simultaneous 95% band | Positive / negative / ties | After removal |"
    )
    print("|---|---:|---:|---:|---:|---:|")
    for k, label in LABELS.items():
        v = t["contrasts"][k]
        print(
            f"| {label} | {v['mean']:+.7f} | {pair(v['ci95'])} | {pair(v['band']) if 'band' in v else '—'} | {v['positive']} / {v['negative']} / {v['ties']} | {v['without_largest']:+.7f} |"
        )
    print(
        "\nWorst span is the maximum cumulative excess over the near predictor. The allowance is a quarter bit, about 0.173287 nats. Counts refer to recipients over the limit or to target positions where the constraint or numerical stop applied. Active constraints count components for the projection and line clips for the scalar control.\n"
    )
    print(
        "| Policy | View | NLL | Worst span | Over limit | Clipped positions | Active constraints | Stops |"
    )
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    for k in ("projected", "line", "proposal", "cap", "buffer", "uncapped"):
        for view in VIEWS:
            r = t["levels"][k][view]
            print(
                f"| {LABELS.get(k,'Projection')} | {view} | {r['nll']:.7f} | {r['worst']:.7f} | {r['above']} | {r.get('bounded','—')} | {r.get('constraints','—')} | {r.get('stops','—')} |"
            )
    if dev:
        print(
            "\nThe joint criterion "
            + ("passed." if t["criteria"]["joint"] else "did not pass.")
            + " Both distance contrasts "
            + (
                "cleared zero."
                if t["criteria"]["distant"]
                else "were required to clear zero and at least one did not."
            )
        )
    print(
        "\n[Aggregate report by domain and view]("
        + ("development" if dev else "training")
        + ".json)"
    )


if __name__ == "__main__":
    p = ArgumentParser(allow_abbrev=False)
    p.add_argument("file", type=Path)
    p.add_argument("--sha256", required=True)
    a = p.parse_args()
    render(read(a.file, a.sha256))
