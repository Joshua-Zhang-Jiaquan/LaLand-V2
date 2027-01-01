"""Read back aggregate mixtures with public development-window commitments."""

from hashlib import sha256
from math import isfinite, isclose, log
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "window_gain"))
import panel_table as baseline

DESIGN = "478fde46c231cb5a50e98d7745649217f616fe4ec2d81a41de611b0b738582c5"
LIMIT = log(2.0) / 256
IDENTITIES = ("short_minus_mix", "full_minus_mix", "gain_over_F1")


def check(valid):
    if not valid:
        raise ValueError("context-mixture replay or summary mismatch")


def close(x, y):
    check(isfinite(x) and isfinite(y) and isclose(x, y, abs_tol=2e-12, rel_tol=1e-12))


def read(path, expected):
    raw = path.read_bytes()
    check(sha256(raw).hexdigest() == expected)
    return json.loads(raw)


def label(x):
    return f"{x['mean']:+.5f} [{x['simultaneous'][0]:+.5f}, {x['simultaneous'][1]:+.5f}]"


def verify(panel, reference, ordinary):
    n = 256 if ordinary else 40
    check(
        panel["cases"] == reference["cases"] and panel["documents"] == reference["documents"] == n
    )
    check(reference["suffix"] == 256 and panel["targets"] == n * reference["suffix"])
    levels = panel["levels"]
    check(set(levels) == set(baseline.ARMS))
    for a, d in levels.items():
        orig = reference["metrics"]["nll"]
        close(d["short"], orig[a + "_4k"]["mean"])
        close(d["full"], orig[a + "_full"]["mean"])
        close(d["gain"], d["short"] - d["mixture"])
        close(d["rescue"], d["full"] - d["mixture"])
        close(d["excess"], d["mixture"] - d["hindsight"])
        check(-1e-12 <= d["excess"] <= LIMIT + 1e-12)
        check(0 <= d["hindsight"] <= min(d["short"], d["full"]) + 1e-12)
        check(d["mixture"] <= (d["short"] + d["full"]) * 0.5 + 1e-12)
        check(
            d["median"] >= -LIMIT - 1e-12 and -LIMIT - 1e-12 <= d["omit_three"] <= d["gain"] + 1e-12
        )
        expected = orig[a + "_4k"]["by_domain"]
        for k in ("gain", "rescue"):
            means = d["domain_" + k]
            check(set(means) == set(expected))
            close(sum(means.values()) / len(means), d[k])
        for domain in expected:
            close(
                d["domain_gain"][domain] - d["domain_rescue"][domain],
                orig[a + "_gain"]["by_domain"][domain],
            )
        counts = [d[k] for k in ("wins", "losses", "ties")]
        check(all(type(x) is int and x >= 0 for x in counts) and sum(counts) == n)

    c = panel["comparisons"]
    check(set(c) == set(IDENTITIES))
    expected = [
        levels["F2"]["gain"],
        levels["F2"]["rescue"],
        levels["F2"]["gain"] - levels["F1"]["gain"],
    ]
    radius = panel["simultaneous_radius"]
    check(isfinite(radius) and radius >= 0)
    for name, value in zip(IDENTITIES, expected):
        row = c[name]
        close(row["mean"], value)
        close(row["simultaneous"][0], value - radius)
        close(row["simultaneous"][1], value + radius)
        lo, hi = row["percentile"]
        check(isfinite(lo) and isfinite(hi) and lo <= hi)
    check(panel["beats_both"] is all(c[k]["simultaneous"][0] > 0 for k in IDENTITIES[:2]))
    check(panel["extra_gain_supported"] is all(c[k]["simultaneous"][0] > 0 for k in IDENTITIES))


def render():
    check(sha256((HERE / "DESIGN.md").read_bytes()).hexdigest() == DESIGN)
    impl = sha256(
        json.dumps(
            [sha256((HERE / f).read_bytes()).hexdigest() for f in ("__init__.py", "__main__.py")],
            separators=(",", ":"),
        ).encode()
    ).hexdigest()
    pins = json.loads((HERE / "pins.json").read_text())
    steps = tuple(sorted(map(int, pins)))
    check(steps and steps == baseline.STEPS[: len(steps)])
    baseline.report()
    tables = {p: [] for p in ("constructed", "ordinary")}
    for step in steps:
        item = read(HERE / f"evidence/step-{step}.json", pins[str(step)])
        ref = read(baseline.HERE / f"evidence/windows-{step}.json", baseline.PINS[step])
        check(
            item["version"] == "context-mixture-v1"
            and item["design"] == DESIGN
            and item["implementation"] == impl
        )
        check(
            item["step"] == step
            and item["positions"] == ref["positions"]
            and item["cap"] == ref["cap"]
        )
        check(
            item["split"] == "development"
            and item["selection"] is False
            and item["training_seed"] == 42
        )
        check(
            item["suffix"] == 256 and item["bound"] == LIMIT and set(item["panels"]) == set(tables)
        )
        check(
            item["bootstrap"] == dict(seed=42, draws=10000, generator="PCG64", numpy=ref["numpy"])
        )
        source = item["source"]
        check(
            source["window_gain"] == baseline.PINS[step]
            and set(source["readers"]) == set(baseline.ARMS)
        )
        for a, row in source["readers"].items():
            proof = read(
                HERE.parent / f"boundary_snapshot/evidence/{a}-{step}.json", row["boundary"]
            )
            check(
                proof["arm"] == a
                and proof["step"] == step
                and proof["sidecars"]["development"] == row["development"]
            )
            check(proof["checkpoint"] == row["checkpoint"] == ref["readers"][a]["checkpoint"])
        for key in tables:
            p = item["panels"][key]
            verify(p, ref["results"][key], key == "ordinary")
            d = p["levels"]["F2"]
            cols = [label(p["comparisons"][k]) for k in IDENTITIES]
            tables[key].append(
                f"| [{step:,}](evidence/step-{step}.json) | {ref['results'][key]['cap']:,} | {d['mixture']:.5f} | "
                + " | ".join(cols)
                + f" | {d['wins']}/{d['losses']}/{d['ties']} | {d['omit_three']:+.5f} |"
            )
    lines = [
        "# Causal context mixture on saved development scores",
        "",
        "All gains are in nats per target. Positive values favor the mixture. The last comparison subtracts F1’s gain over 4K from F2’s. Brackets give 95% simultaneous bands within one panel and step. W/L/T compares F2 with its 4K view. The last column removes the three largest gains over 4K.",
        "",
    ]
    for key, title in (
        ("constructed", "Constructed histories · 40 packed rows"),
        ("ordinary", "Ordinary control · 256 packed rows"),
    ):
        lines.extend(
            [
                f"## {title}",
                "",
                "| Step | Full view | F2 mixture | Gain over 4K | Gain over full | Extra gain vs F1 | W/L/T | Omit three |",
                "|---:|---:|---:|---:|---:|---:|---:|---:|",
                *tables[key],
                "",
            ]
        )
    lines.extend(
        [
            "The [design](DESIGN.md) fixes step 11,778 on constructed histories as primary. The other stops are repeated exploratory observations. Scoring an observed continuation needs both context views. These scores measure no runtime savings. The [receipts](pins.json) bind the complete four-reader summaries."
        ]
    )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    print(render(), end="")
