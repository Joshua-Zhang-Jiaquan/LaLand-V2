"""Verify and render public evidence for the additive decomposition."""

from argparse import ArgumentParser
from hashlib import sha256
from math import fsum, isfinite, log
from . import report
from .report import ARMS, HERE, LABELS, digits, eq, need, sums


DESIGN = "094ef2b64739c294cf0f26216dc466be7987ab83d0e8c3de2053113d79f98c19"
REF = "365a4d56524a6848a684018d3164eab23caf947922c1f706d81adde4a2512c3b"
SCORES = ("digit_nll", "digit_credit", "assignment_nll", "assignment_credit")
FIELDS = ("kl", *SCORES)
PATHS = ("live", "projected", "held")
KEYS = tuple(p + "_" + k for p in PATHS for k in FIELDS)


def change(row, p, k):
    sign = 1 if k.endswith("credit") else -1
    return sign * (row[p + "_" + k] - row["live_" + k])


def check(row, base, old):
    need(set(row) == set(KEYS))
    need(
        all(
            type(x) in (float, int) and isfinite(x) and x >= -1e-11
            for x in row.values()
        )
    )
    for p in PATHS:
        for kind in ("assignment", "digit"):
            start = p + "_" + kind
            acc = row[start + "_credit"]
            need(acc <= 1 and row[start + "_nll"] + 1e-10 >= log(2) * (1 - acc))
    eq(row["live_kl"], 0)
    for k in ("assignment_nll", "assignment_credit"):
        eq(row["live_" + k], base[k])
    eq(row["live_digit_credit"], old["digit_choice"] / old["prompts"])
    eq(row["live_digit_nll"], old["first_nll"] - old["digit_nll"])
    for field in ("kl", "assignment_nll", "digit_nll"):
        # Convex along the interaction direction at t = 0, 1, 4.
        need(
            row["held_" + field] + 3 * row["live_" + field] + 1e-9
            >= 4 * row["projected_" + field]
        )


def sources():
    need(sha256((HERE / "ADDITIVE.md").read_bytes()).hexdigest() == DESIGN)
    prior = sums.read(HERE / "results.json", REF)
    report.audit(prior)
    orig = sums.read(digits.HERE / "errors.json", prior["digit_hash"])
    return prior, orig


def audit(data):
    base, old = sources()
    need(set(data) == {"protocol", "assignment", "readers", "paired"})
    need(data["protocol"] == DESIGN and data["assignment"] == REF)
    need(set(data["readers"]) == set(data["paired"]) == set(ARMS))
    for a in ARMS:
        reader = data["readers"][a]
        need(set(reader) == set(sums.DOMAINS))
        need(set(data["paired"][a]) == set(LABELS))
        for d, levels in reader.items():
            need(set(levels) == set(LABELS))
            for m, row in levels.items():
                check(
                    row,
                    base["readers"][a][d][m],
                    old["readers"][a]["by_language"][d][m],
                )
            if a == "F1":
                need(levels["live"] == levels["feedback_off"])
        for mode, values in reader["all"].items():
            for k, v in values.items():
                eq(
                    2 * v,
                    fsum(reader[lang][mode][k] for lang in ("english", "chinese")),
                )
            pairs = data["paired"][a][mode]
            need(set(pairs) == set(PATHS[1:]))
            for path, item in pairs.items():
                need(set(item) == set(SCORES))
                for k, trip in item.items():
                    need(type(trip) is list and len(trip) == 3)
                    need(all(type(z) in (int, float) and isfinite(z) for z in trip))
                    need(trip[1] <= trip[2])
                    if k.endswith("credit"):
                        need(all(abs(z) <= 1.0 + 1e-12 for z in trip))
                    eq(trip[0], change(values, path, k))


def render(data):
    audit(data)
    yield "# Reconstructing a missing pair of edits\n"
    yield "[Method](ADDITIVE.md) · [Aggregates](additive_results.json) · [Answers without assistance](../sums_262/README.md)\n"
    yield (
        "Each cell contains a distribution over the ten digits. Digit losses and KL from the live reader use nats per prompt. Matching loss uses nats per family and supplies the four correct leading digits to the scorer. Credit splits ties. A held cell is reconstructed from three other predictions in the same family. All 40 families were inspected previously.\n"
    )
    yield "| Reader | Intervention | Score | KL | Digit NLL | Digit credit | Matching NLL | Matching credit |"
    yield "|---|---|---|---:|---:|---:|---:|---:|"
    for a in ARMS:
        for m, label in LABELS.items():
            row = data["readers"][a]["all"][m]
            for p in PATHS:
                values = [row[p + "_" + k] for k in FIELDS]
                yield f"| {a} | {label} | {p} | %.6f | %.5f | %.2f%% | %.5f | %.2f%% |" % (
                    values[0],
                    values[1],
                    100 * values[2],
                    values[3],
                    100 * values[4],
                )
    yield "\n## Paired changes for intact readers\n"
    yield (
        "Positive numbers favor the reconstruction. The intervals are pointwise 95% ranges over 10,000 resamples of families within each language, conditional on training seed 42. Credit changes use percentage points. The [aggregate](additive_results.json) includes every intervention.\n"
    )
    yield "| Reader | Score | Digit loss saved | Digit credit gain | Matching loss saved | Matching credit gain |"
    yield "|---|---|---:|---:|---:|---:|"
    for a in ARMS:
        for p in PATHS[1:]:
            row = data["paired"][a]["live"][p]

            def show(k):
                f = 100 if k.endswith("credit") else 1
                return "%+.5f [%+.5f, %+.5f]" % tuple(v * f for v in row[k])

            yield f"| {a} | {p} | " + " | ".join(map(show, SCORES)) + " |"


if __name__ == "__main__":
    p = ArgumentParser(allow_abbrev=False)
    p.add_argument("--sha256", required=True)
    data = sums.read(HERE / "additive_results.json", p.parse_args().sha256)
    print("\n".join(render(data)))
