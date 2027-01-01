"""Rebuild the arithmetic error tables from verified aggregates on CPU."""

from argparse import ArgumentParser
from hashlib import sha256
from math import isclose, isfinite, log1p
from pathlib import Path

from sums_262 import table as sums

HERE = Path(__file__).resolve().parent
DESIGN = "960305213c90660c0d22d00933005b2b241f04ff4bd7dbbd878e03facfc193db"
LOSS = ("first_nll", "digit_nll", "family_nll", "correct_nll")
COUNT = (
    "first",
    "exact",
    *(f"{x}_{j}" for x in ("wrong", "wrong_digit", "non_digit") for j in (1, 2, 3)),
)
TIES = ("choice", "digit_choice")
LABELS = dict(
    live="Intact",
    copy_off="No pointer",
    feedback_off="No feedback",
    linear_off="No linear",
    sparse_off="No sparse or pointer",
    memory_off="No memory",
)
ARMS = ("F1", "F2")


def need(ok):
    if not ok:
        raise ValueError("inconsistent arithmetic evidence")


def eq(x, y):
    need(isclose(x, y, abs_tol=1e-10, rel_tol=1e-10))


def verify_row(row, n, reference):
    need(set(row) == set(COUNT + LOSS + TIES + ("prompts",)))
    need(
        row["prompts"] == n
        and all(type(row[k]) is int and 0 <= row[k] <= n for k in COUNT)
    )
    need(all(type(row[k]) in (float, int) and isfinite(row[k]) for k in LOSS + TIES))
    need(
        row["first"]
        == n - row["wrong_1"]
        == row["exact"] + row["wrong_2"] + row["wrong_3"]
    )
    for i in (1, 2, 3):
        need(row[f"wrong_{i}"] == row[f"non_digit_{i}"] + row[f"wrong_digit_{i}"])
    need(0 <= row["digit_choice"] <= row["choice"] + 1e-10 and row["choice"] <= n)
    need(
        row["digit_nll"] >= -log1p(1e-5) - 1e-10
        and all(row[k] >= -1e-10 for k in LOSS[2:])
    )
    eq(row["first_nll"], sum(row[k] for k in LOSS[1:]))
    for key in ("first_nll", "prompts", "choice", "first", "exact"):
        eq(row[key], reference[key])


def contrast(result, left, right):
    need(set(result) == set(("first", "exact", *LOSS)))
    for k, (point, lo, hi) in result.items():
        need(
            all(type(t) in (float, int) and isfinite(t) for t in (point, lo, hi))
            and lo <= hi
        )
        if k in LOSS:
            eq(point, right[k] - left[k])
        else:
            need(-1 <= lo <= hi <= 1)
            eq(point, (left[k] - right[k]) / 160)
    eq(result["first_nll"][0], sum(result[k][0] for k in LOSS[1:]))


def audit(result):
    need(
        set(result)
        == {
            "panel",
            "span",
            "step",
            "protocol",
            "training_seed",
            "readers",
            "contrasts",
            "resampling",
        }
        and sha256((HERE / "DESIGN.md").read_bytes()).hexdigest()
        == DESIGN
        == result["protocol"]
        and result["step"] == 11650
        and result["training_seed"] == 42
        and result["span"] == 262144
        and result["panel"] == sums.PANEL
        and set(result["readers"]) == set(ARMS)
        and set(result["contrasts"]) == {"F1", "F2", "F2_vs_F1"}
        and result["resampling"]
        == dict(draws=10000, per_language=20, unit="family", seed=42, generator="PCG64")
    )
    live = {}
    for arm, doc in result["readers"].items():
        old = sums.read(sums.HERE / "evidence" / f"{arm}-11650.json", doc["aggregate"])
        bound = sums.boundary(arm, doc["boundary"])
        need(
            old["receipt"] == doc["receipt"]
            and old["identity"]["checkpoint"]
            == bound["checkpoint"]
            == doc["checkpoint"]
            and old["identity"]["arm"] == arm
            and old["identity"]["step"] == 11650
            and old["panel"] == sums.PANEL
        )
        groups = doc["by_language"]
        need(set(groups) == set(sums.DOMAINS))
        for d, cells in groups.items():
            need(set(cells) == set(LABELS))
            for mode, r in cells.items():
                verify_row(r, 160 if d == "all" else 80, old["results"][d][mode])
        c = groups["all"]
        for mode, r in c.items():
            for k in COUNT + LOSS + TIES:
                scale = 2 if k in LOSS else 1
                eq(
                    scale * r[k],
                    groups["english"][mode][k] + groups["chinese"][mode][k],
                )
        if arm == "F1":
            need(c["live"] == c["feedback_off"])
        live[arm] = c["live"]
        comparisons = result["contrasts"][arm]
        need(set(comparisons) == set(LABELS) - {"live"})
        for mode, v in comparisons.items():
            contrast(v, live[arm], c[mode])
    contrast(result["contrasts"]["F2_vs_F1"], live["F2"], live["F1"])


def render(result):
    audit(result)
    lines = [
        "# First error in a three-digit answer",
        "",
        "[Design](DESIGN.md) · [Matched arithmetic task](../sums_262/TABLES.md) · [Aggregate replay](errors.json)",
        "",
        "Each row covers the same 160 prompts in 40 families. Entries D1 to D3 count the first wrong digit by position. The number in parentheses counts first errors outside the digit alphabet, included in the preceding count. Exact requires all three tokens.",
        "",
        "| Reader | Mode | D1 | D2 | D3 | Exact | Ten-way | Four-way |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ARMS:
        r = result["readers"][arm]["by_language"]["all"]
        for name, label in LABELS.items():
            v = r[name]
            misses = " | ".join(f'{v["wrong_"+j]} ({v["non_digit_"+j]})' for j in "123")
            lines.append(
                f'| {arm} | {label} | {misses} | {v["exact"]} | {v["digit_choice"]:.2f} | {v["choice"]:.2f} |'
            )
    lines += [
        "",
        "Ten-way and four-way credit restrict only the leading digit after generation and divide ties. The four-way set uses the family answers.",
        "",
        "## Leading digit loss in nats",
        "",
        "The digit, set and answer columns sum to the total before rounding. They measure loss for selecting a digit, then a member of the family set conditional on a digit, then the correct answer within that set.",
        "",
        "| Reader | Mode | Digit | Set | Answer | Total |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for arm in ARMS:
        for name, label in LABELS.items():
            v = result["readers"][arm]["by_language"]["all"][name]
            lines.append(
                f"| {arm} | {label} | "
                + " | ".join(f"{v[k]:.5f}" for k in (*LOSS[1:], LOSS[0]))
                + " |"
            )
    lines += [
        "",
        "## Paired effects",
        "",
        "Positive values favor the first model or the intact reader. Accuracy differences are in percentage points. Loss reductions are in nats. The 95% intervals condition on this reused panel, with 10,000 resamples of whole families within language. This follow-up uses seed 42 for the draws. The original arithmetic table uses 2027. Intervals are pointwise and exploratory.",
        "",
        "| Comparison | First correct | All correct | First-digit NLL saved |",
        "|---|---:|---:|---:|",
    ]

    def interval(v, s):
        p, l, h = v
        return f"{s*p:+.4f} [{s*l:+.4f}, {s*h:+.4f}]"

    effects = result["contrasts"]
    rows = [("F2 vs F1", effects["F2_vs_F1"])]
    for arm in ARMS:
        rows.extend(
            (arm + " vs " + label.lower(), effects[arm][name])
            for name, label in LABELS.items()
            if name != "live"
        )
    for label, c in rows:
        lines.append(
            "| "
            + label
            + " | "
            + " | ".join(
                interval(c[k], s)
                for k, s in (("first", 100), ("exact", 100), ("first_nll", 1))
            )
            + " |"
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = ArgumentParser(allow_abbrev=False)
    parser.add_argument("--sha256", required=True)
    print(render(sums.read(HERE / "errors.json", parser.parse_args().sha256)), end="")
