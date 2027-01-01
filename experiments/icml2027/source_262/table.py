"""Public replay of the two-source comparison, without a model or training text."""

from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
PINS = {
    11394: "14d2be454804f9a13100be0579aa225e29ecfc0435c05de661b623a90fd4b030",
    11650: "8fd64ff3d5ee8f2bb31e89008a159c6d44dac202880ccafe7d8bba1d0759a918",
}
STEPS = {11394: (131072, 7852516352), 11650: (262144, 8926258176)}
COMPARISONS = {"F2_vs_first": "F2_first", "F2_vs_F1": "F1"}
MODELS = ("F2", "F2_first", "F1", *COMPARISONS)
LABELS = ("F2", "F2 first only", "F1", "F2 gain vs first only", "F2 gain vs F1")
SOURCES = ("A", "B", "mean")
LEVELS = ("full", "short", "exchanged")
EFFECTS = ("length", "exchange")
PROTOCOL = "588500cf040ea5697c47abcef3a35a6b4a959cee1a537b0c59b7b5faadcad0ab"
INPUTS = "ed6ff3682f05a9670592a69f6e9955964a1a1d32ebdd1bdb6083af64df8eb324"


def require(ok):
    if not ok:
        raise ValueError("inconsistent two-source training record")


def match(value, ref):
    require(isclose(value, ref, rel_tol=0, abs_tol=2e-13))


def read(path, pin):
    require(path.is_file() and not path.is_symlink())
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == pin)
    return json.loads(raw)


def verify_scores(rows, signs):
    require(set(rows) == set(signs) == set(MODELS))
    for key in MODELS:
        row = rows[key]
        require(set(row) == {*LEVELS, *EFFECTS})
        for field, values in row.items():
            require(set(values) == set(SOURCES))
            require(all(type(x) is float and isfinite(x) for x in values.values()))
            match(values["mean"], (values["A"] + values["B"]) / 2)
            if field in LEVELS and key not in COMPARISONS:
                require(min(values.values()) >= 0)
        for source in SOURCES:
            for metric, field in zip(EFFECTS, LEVELS[1:], strict=True):
                effect = row[field][source] - row["full"][source]
                match(row[metric][source], -effect if key in COMPARISONS else effect)
            if key in COMPARISONS:
                ref = rows[COMPARISONS[key]]
                for field in row:
                    diff = ref[field][source] - rows["F2"][field][source]
                    match(row[field][source], diff if field in LEVELS else -diff)
        fields = (*EFFECTS, "full") if key in COMPARISONS else EFFECTS
        flags = {m: {s: (v > 0) - (v < 0) for s, v in row[m].items()} for m in fields}
        both = {s: all(flags[m][s] == 1 for m in EFFECTS) for s in SOURCES[:2]}
        require(
            signs[key]
            == dict(**flags, both_positive=both, both_on_each=all(both.values()))
        )


def checked(step, record):
    width, positions = STEPS[step]
    expected = dict(
        schema="intact-sources-study-v1",
        seed=42,
        step=step,
        study=PROTOCOL,
        inputs=INPUTS,
        minimum_distance=262145,
        distinct_parents=2,
        short=262144,
        full=266240,
        exchanged=3840,
    )
    common = dict(split="training", targets=2048, windows_per_parent=4)
    summary = record["observations"]
    require(all(record[k] == v for k, v in expected.items()))
    require(record["primary"] is (step == 11650))
    for section in (record, summary):
        require(
            section["cross_domain"] is True
            and section["eligible_for_selection"] is False
        )
        require(all(section[k] == v for k, v in common.items()))
    require(summary["parents"] == 2 and summary["targets_per_parent"] == 1024)
    readers = record["eligibility"]
    require([r["arm"] for r in readers] == ["F1", "F2"])
    for key in ("checkpoint", "decision", "receipt", "boundary", "report"):
        require(len({r[key] for r in readers}) == 2)
        require(all(re.fullmatch("[0-9a-f]{64}", r[key]) for r in readers))
    for r, decodes in zip(readers, (36, 78), strict=True):
        arm = r["arm"]
        file = f"{arm}-{step}.json"
        b = read(HERE.parent / "boundary_snapshot" / "evidence" / file, r["boundary"])
        require(b["arm"] == arm and b["step"] == step and b["seed"] == 42)
        require(b["reported_gate"] is True and b["width"] == width)
        require(
            b["checkpoint"] == r["checkpoint"]
            and b["positions"] == r["positions"] == positions
        )
        require(
            r["work"]
            == dict(
                committed=7938560,
                decodes=decodes,
                tiles=4 * decodes,
                vocab_rows=256 * decodes,
            )
        )
    require(set(summary["scores"]) == set(summary["signs"]) == {"on", "off"})
    for switch, rows in summary["scores"].items():
        verify_scores(rows, summary["signs"][switch])
    return summary


def series():
    require(tuple(PINS) == tuple(STEPS)[: len(PINS)])
    require(sha256((HERE / "DESIGN.md").read_bytes()).hexdigest() == PROTOCOL)
    read(HERE / "inputs.json", INPUTS)
    directory = HERE / "evidence"
    require(
        {p.name for p in directory.glob("step-*.json")}
        == {f"step-{s}.json" for s in PINS}
    )
    records = {s: read(directory / f"step-{s}.json", p) for s, p in PINS.items()}
    require(len({r["implementation"] for r in records.values()}) == 1)
    for field in ("decision", "checkpoint", "receipt"):
        require(
            len({b[field] for r in records.values() for b in r["eligibility"]})
            == 2 * len(PINS)
        )
    return {s: checked(s, r) for s, r in records.items()}


def triple(values, signed):
    fmt = "+.9f" if signed else ".7f"
    return " / ".join(format(values[s], fmt) for s in SOURCES)


def render():
    rows = series()
    lines = [
        "# What changes beyond 262,144 tokens?",
        "",
        "Each entry lists **source A / source B / equal mean** in nats per target. The two sources are from different domains. Each contributes 1,024 targets in four windows with overlapping prefixes. Treat these as training examples. No population interval or model selection follows from two sources.",
        "",
        "A positive length effect favors 266,240 tokens over the last 262,144. A positive exchange effect favors the intact opening over 3,840 tokens from the other source. For the two gain rows, full loss is comparator minus F2, while each effect is F2 minus comparator. The last column requires both effects to be strictly positive on both sources, before rounding.",
        "",
        "Step 11,394 is the earlier reading. The primary reading at step 11,650 uses F2 with its pointer on. First only disables the residual query in F2. F1 is a separately trained control.",
        "",
    ]
    if 11650 not in rows:
        lines += ["**The primary reading is pending.**", ""]
    for switch in ("on", "off"):
        lines += [
            f"## Pointer {switch}",
            "",
            "| Reader | Training step | Full loss or gain | Length effect | Exchange effect | Both on both |",
            "|---|---:|---:|---:|---:|---|",
        ]
        for key, label in zip(MODELS, LABELS, strict=True):
            for step, data in rows.items():
                vals = data["scores"][switch][key]
                yes = "Yes" if data["signs"][switch][key]["both_on_each"] else "No"
                fields = [
                    triple(vals[name], name != "full" or key in COMPARISONS)
                    for name in ("full", *EFFECTS)
                ]
                ref = f"[{step:,}](evidence/step-{step}.json)"
                lines.append("| " + " | ".join([label, ref, *fields, yes]) + " |")
        lines.append("")
    lines += [
        "These estimates use frozen CPU BF16 scoring. Rebuild with `python -BS -m source_262.table` from `experiments/icml2027`. See the [protocol](DESIGN.md) and [measurements](README.md)."
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    print(render(), end="")
