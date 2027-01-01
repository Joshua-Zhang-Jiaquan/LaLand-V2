"""Reconcile the primary F2 series, including every observed stage and pointer control."""

from hashlib import sha256
import json
from math import isclose, isfinite, fsum
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORDER = {10882: 65536, 11394: 131072, 11650: 262144, 11778: 524288}
POSITIONS = {10882: 6778774528, 11394: 7852516352, 11650: 8926258176, 11778: 10**10}
DOMAINS = ("english", "chinese", "math", "qa")
OLD = "788641dff7071ea8d72aa85ad76437de9ea5bfb0f3c953bc68287b7177a998da"
PANEL = "a3c6a92a861ad2d8f3b47816bda943abada4b577ed04054a35c214d36245df44"
DESIGN = "61ee203d5c20ca7d415b64493c69d73ecf7145045e631a2c8bc576df0cb38095"
CODE = "7e39fce12542e0c93a7a5b3461702ab69297856142f1fc08a0adfcde5e591215"
PINS = {
    10882: "9c9d10fb1f7711e923bc1ea054a592dc24528d61850ea28698280b17d2a4ce0f",
    11394: "13c3aaee4c2cd69abce9af0306596f268565f19f41e711d331d3f3c271e8f1fc",
    11650: "02cad6607aec972ca549359c486342a4491e1ee53cf77e3bd6615641c17139a1",
    11778: "bba7a0d89d3af90c41c69719672f05a6f00aeae62d3b6b4dd2c5de07b63f416e",
}


def require(ok):
    if not ok:
        raise ValueError("inconsistent same-text development record")


def read(path, pin):
    require(path.is_file() and not path.is_symlink())
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == pin)
    return json.loads(raw)


def eq(a, b):
    require(isclose(a, b, abs_tol=2e-12, rel_tol=0.0))


def values(cell):
    domains = cell["by_domain"]
    require(set(domains) == set(DOMAINS))
    lo, hi = cell["ci95"]
    out = tuple(domains[d] for d in DOMAINS)
    require(all(type(x) is float and isfinite(x) for x in (*out, lo, hi, cell["mean"])))
    require(lo <= hi)
    eq(cell["mean"], fsum(out) / len(out))
    counts = [cell[k] for k in ("positive", "negative", "ties")]
    require(all(type(x) is int and x >= 0 for x in counts) and sum(counts) == 16)
    return out


def subtract(diff, left, right):
    for delta, x, y in zip(values(diff), values(left), values(right), strict=True):
        eq(delta, x - y)


def check(step, d, old, boundary):
    require(
        (d["seed"], d["step"], d["split"], d["panel"], d["old"])
        == (42, step, "development", PANEL, OLD)
    )
    require(d["analysis"] == CODE and d["primary"] == "F2.gap.base")
    require(
        (d["documents"], d["targets"], d["bytes"], d["draws"])
        == (16, 4096, 15312, 10000)
    )
    require(d["reference"] == "Qwen3.5-4B" and d["qwen"] == old["scores"]["Qwen"])
    require(
        d["method"] == "equal-domain-ratio-of-sums"
        and d["units"] == "bits per UTF-8 target byte"
    )
    require(list(d["readers"]) == ["F2"] and d["differences"] is None)
    r = d["readers"]["F2"]
    h = r["header"]
    ident = h["identity"]
    require(
        h["panel"] == PANEL
        and h["seed"] == 42
        and h["text_parameters"] == 200693283
        and h["precision"] == "cpu-bf16"
        and h["split"] == "development"
        and h["plan"] == DESIGN
    )
    require(boundary["reported_gate"] is True and boundary["width"] == ORDER[step])
    require(
        ident["cycle"] == 4
        and ident["positions"] == boundary["positions"] == POSITIONS[step]
    )
    for name, expected in (("step", step), ("seed", 42), ("arm", "F2")):
        require(ident[name] == boundary[name] == expected)
    require(ident["checkpoint"] == boundary["checkpoint"])
    for policy in ("base", "fixed", "static", "posterior"):
        subtract(r["gap"][policy], r["native"][policy], d["qwen"][policy])
        subtract(
            r["pointer_gain"][policy], r["pointer_off"][policy], r["native"][policy]
        )
        subtract(
            r["gap_reduction_since_9728"][policy], old["gaps"][policy], r["gap"][policy]
        )
        if policy != "base":
            subtract(
                r["gap_reduction_by_policy"][policy], r["gap"]["base"], r["gap"][policy]
            )
    return r


def series():
    old = read(HERE.parent / "shared_overlay/paired-9728.json", OLD)["results"]
    require(sha256((HERE / "DESIGN.md").read_bytes()).hexdigest() == DESIGN)
    require(sha256((HERE / "paired.py").read_bytes()).hexdigest() == CODE)
    require(tuple(PINS) == tuple(ORDER)[: len(PINS)])
    require(
        {p.name for p in (HERE / "evidence").glob("f2-*.json")}
        == {f"f2-{n}.json" for n in PINS}
    )
    rows = {}
    for n, pin in PINS.items():
        d = read(HERE / f"evidence/f2-{n}.json", pin)
        mark = d["readers"]["F2"]["header"]["boundary"]
        boundary = read(HERE.parent / f"boundary_snapshot/evidence/F2-{n}.json", mark)
        rows[n] = check(n, d, old, boundary)
        joint = HERE / f"evidence/all-{n}.json"
        if joint.exists():
            all_four = json.loads(joint.read_bytes())
            require(
                all_four["readers"]["F2"] == rows[n] and all_four["qwen"] == d["qwen"]
            )
    require(len({row["receipt"] for row in rows.values()}) == len(rows))
    return old, rows


def band(x):
    lo, hi = x["ci95"]
    return f"{x['mean']:+.5f} [{lo:+.5f}, {hi:+.5f}]"


def render():
    old, rows = series()
    lines = [
        "# F2 and Qwen3.5-4B on the same text",
        "",
        "Every model uses a 3,840-token prefix and 256 target tokens per document. Lower bits per UTF-8 target byte is better. The 16 shared texts contain 15,312 target bytes. Four texts per domain contribute equal total weight per domain. The training width changes while the scoring window stays at 4K.",
        "",
    ]
    for policy, title in (
        ("base", "Native predictions"),
        ("posterior", "Online cache on both models"),
        ("fixed", "Fixed blend on both models"),
        ("static", "Static control on both models"),
    ):
        baseline = old["scores"]
        q = baseline["Qwen"][policy]["mean"]
        lines.extend(
            [
                "## " + title,
                "",
                "| Step | F2 | F2 pointer off | Qwen | F2 minus Qwen [95%] | Gap reduction since 9,728 [95%] | Improved / worse / tied texts |",
                "|---:|---:|---:|---:|---|---|---|",
                f"| [9,728](../shared_overlay/paired-9728.json) | {baseline['F2'][policy]['mean']:.5f} | {baseline['F2_off'][policy]['mean']:.5f} | {q:.5f} | {band(old['gaps'][policy])} | Reference | — |",
            ]
        )
        for n, r in rows.items():
            change = r["gap_reduction_since_9728"][policy]
            signs = " / ".join(str(change[k]) for k in ("positive", "negative", "ties"))
            lines.append(
                f"| [{n:,}](evidence/f2-{n}.json) | {r['native'][policy]['mean']:.5f} | {r['pointer_off'][policy]['mean']:.5f} | {q:.5f} | {band(r['gap'][policy])} | {band(change)} | {signs} |"
            )
        lines.append("")
    lines.append(
        "The paired 95% intervals use 10,000 resamples within domains. Signs count individual texts. The comparison reuses development data at seed 42. It cannot isolate training width from additional training or establish a long-context advantage. See the [protocol](DESIGN.md) and [replay](README.md)."
    )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    print(render(), end="")
