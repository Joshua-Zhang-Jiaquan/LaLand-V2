"""Verify externally witnessed step-11650 public aggregates and print Markdown."""

from argparse import ArgumentParser
from math import isclose, isfinite, log
from pathlib import Path

import boundary_snapshot as snapshots
from boundary_snapshot.report import verify
from gate_margins.table import link
from restart_audit import check, digest, file_hash, read

HERE = Path(__file__).resolve().parent
DESIGN = "3d20a14f98d3fc49ab5b7dd453f589552c5f7beaf15ad1e773b1c9e5124106cc"
PANEL = "c3524ad79914e1c355aeadae5d1fdc4608aaf789bca5cfd71e58e195dedf1768"
# Earlier margin cards, then the immediately preceding checkpoint profile.
PINS = {
    "F1": (
        "b43992720b0c8bd6cffed1c2c4175bf47949d31380f2d74029dbe9fb1c454ee1",
        "1e035f7923ce0d513707ab89f3ce26a93e23769557ca8447cf59991d74a47f40",
        "393483b1d904aaf8c55eb4189e39628d64a377476253fcf46299941e2506e399",
    ),
    "F2": (
        "68f06df832539d9f59dbca2ef6113ad25d39587c8eb1e892fd5beb620e592363",
        "fbecb394f25bb24f3d971a1c28cc5a866e10d33320c588ee531043367f2a327e",
        "f184dbcddffaea4d0b17a91f30f6facee3006ca5653a3536b6db6315f7394f8b",
    ),
}
DOMAINS = ("english", "chinese", "all")
MODES = ("live", "feedback_off", "copy_off", "linear_off", "sparse_off", "memory_off")
PAGES = ("both_pages", "target_on_selected_page", "alternative_on_selected_page")
COUNTS = (*PAGES, "first", "exact", "joint", "joint_choice")
MEANS = ("first_nll", "x_margin", "y_margin")
OUTCOMES = ("exact", "choice", *MEANS)


def number(x):
    return type(x) in (int, float) and isfinite(x)


def close(x, y):
    check(number(x) and isclose(x, y, rel_tol=1e-12, abs_tol=1e-12), "inconsistent totals")


def boundary(arm, expected):
    root = HERE.parent / "boundary_snapshot/evidence"
    margins = HERE.parent / "gate_margins/evidence"
    b = read(root / f"{arm}-11650.json", expected)
    before = read(root / f"{arm}-11514.json", PINS[arm][2])
    verify(b, before)
    check(
        b["arm"] == arm and b["step"] == 11650 and b["width"] == 262144
        and b["reported_gate"] is True and b["sidecars"]["extra"] != b["sidecars"]["development"]
        and all(b["sidecars"][k] == before["sidecars"][k] for k in ("profile", "replay")),
        "wrong boundary or failed development check",
    )
    prior = {(arm, n): read(margins / f"{arm}-{n}.json", p)
             for n, p in zip((10882, 11394), PINS[arm][:2], strict=True)}
    card = read(margins / f"{arm}-11650.json")
    check((card["arm"], card["step"]) == (arm, 11650), "wrong gate card")
    link(card, prior, {(arm, 11650): b})
    return b


def check_row(r, n):
    m = 4 * n
    check(set(r) == {"families", "prompts", *COUNTS, "choice", *MEANS}
          and (r["families"], r["prompts"]) == (n, m)
          and all(type(r[k]) is int and 0 <= r[k] <= m for k in ("families", "prompts", *COUNTS))
          and all(number(r[k]) for k in (*MEANS, "choice")), "family coverage or counts")
    check(
        r["both_pages"] + max(r[k] for k in PAGES[1:]) <= m
        and 4 * r["joint"] <= r["exact"] <= min(3 * n + r["joint"], r["first"])
        and max(4 * r["joint_choice"], r["first"] / 4) <= r["choice"] + 1e-12
        and r["choice"] <= 3.5 * n + r["joint_choice"] / 2 + 1e-12
        and r["joint_choice"] <= n and 0 <= r["choice"] <= m
        and r["first_nll"] >= 0
        and r["first_nll"] * m >= (m - r["first"]) * (log(2) - 1e-5)
        and min(r["x_margin"], r["y_margin"]) >= -r["first_nll"] - 1e-12,
        "impossible answer, route, tie or margin",
    )
    close(12 * r["choice"], round(12 * r["choice"]))


def levels(results, arm):
    check(set(results) == set(DOMAINS), "development languages")
    for lang, modes in results.items():
        check(set(modes) == set(MODES), "missing control")
        for mode, r in modes.items():
            check_row(r, 40 if lang == "all" else 20)
            for k in PAGES:
                expected = 0 if mode in MODES[-2:] else modes["live"][k]
                check(r[k] == expected, "routing drift")
        if arm == "F1":
            check(modes["live"] == modes["feedback_off"], "single-read feedback drift")
    for mode in MODES:
        en, zh, total = (results[k][mode] for k in DOMAINS)
        for k, v in total.items():
            close(v, (en[k] + zh[k]) / (2 if k in MEANS else 1))


def paired(rows, left, right, null=False):
    check(set(rows) == set(OUTCOMES), "paired outcome coverage")
    for k, r in rows.items():
        scale = 160 if k in ("exact", "choice") else (-1 if k == "first_nll" else 1)
        check(set(r) == {"gain", "interval"} and type(r["interval"]) is list
              and len(r["interval"]) == 2 and all(map(number, r["interval"])),
              "missing or invalid interval")
        close(r["gain"], (left[k] - right[k]) / scale)
        lo, hi = r["interval"]
        check(lo <= hi and (not null or lo == hi == 0), "invalid paired interval")
        if scale == 160:
            # Percentiles interpolate multiples of 1/160 on a 1/40 grid
            # for 10,000 draws. Four-way ties have denominators 1, 2, 3 or 4.
            unit = 160 * 40 * (12 if k == "choice" else 1)
            check(-1 <= lo <= hi <= 1
                  and ((left[k] != 0 and right[k] != 160) or hi <= 0)
                  and ((right[k] != 0 and left[k] != 160) or lo >= 0)
                  and all(abs(x * unit - round(x * unit)) < 1e-6 for x in (lo, hi)),
                  "infeasible accuracy interval")


def single(data, arm, receipt):
    fields = {"version", "span", "panel", "identity", "receipt", "implementation",
              "results", "paired_interventions"}
    identity = dict(arm=arm, seed=42, cycle=4, step=11650, checkpoint=receipt["checkpoint"],
                    source=snapshots.SOURCE, release=snapshots.RELEASE, positions=receipt["positions"])
    check(receipt["arm"] == arm and receipt["step"] == 11650
          and receipt["positions"] == snapshots.positions(11650)
          and set(data) == fields and data["version"] == "distant-sums-dev-v1"
          and type(data["span"]) is int and data["span"] == 262144 and data["panel"] == PANEL
          and digest(data["identity"]) == digest(identity)
          and all(snapshots.pin(data[k]) for k in ("receipt", "implementation"))
          and data["implementation"] != "241872d37bad88c213c6c41265ffe912ed6ddb23e6a1eb644b79e5257f529eeb"
          and set(data["paired_interventions"]) == set(MODES[1:]), "reader or panel binding")
    levels(data["results"], arm)
    rows = data["results"]["all"]
    for m, effects in data["paired_interventions"].items():
        paired(effects, rows["live"], rows[m], arm == "F1" and m == "feedback_off")


def audit(f1, f2, pair, b1, b2):
    single(f1, "F1", b1)
    single(f2, "F2", b2)
    expected = dict(f2, baseline=f1["identity"], baseline_receipt=f1["receipt"],
                    paired_models=pair["paired_models"])
    check(b1["checkpoint"] != b2["checkpoint"] and f1["receipt"] != f2["receipt"]
          and f1["implementation"] == f2["implementation"]
          and digest(expected) == digest(pair), "unmatched reader replay")
    paired(pair["paired_models"], f2["results"]["all"]["live"], f1["results"]["all"]["live"])


def render(f1, f2, pair):
    a, b = (data["results"]["all"]["live"] for data in (f1, f2))
    yield "# Two distant operands at 262,144 positions\n"
    yield (f"**Joint exact generation** was {a['joint']}/40 families for F1 and "
           f"{b['joint']}/40 for F2. The readers generated all three digits correctly on "
           f"{a['exact']}/160 and {b['exact']}/160 prompts respectively. "
           f"The mean x and y margins were {a['x_margin']:+.5g} and {a['y_margin']:+.5g} "
           f"nats for F1 and {b['x_margin']:+.5g} and {b['y_margin']:+.5g} for F2. "
           "A joint success requires all four answers in a family. A reader blind to one "
           "operand can still solve two variants. Even two positive mean margins can "
           "coexist with zero joint successes.\n")
    yield ("Both flat readers passed the 262,144-position development check and its "
           "additional 131,072-position check at update 11,650. Each operand is 137,920 to 255,552 positions from "
           "the query, measured page end to page start. This tests two deliberately "
           "easy-to-locate records within 262,144 positions.\n")
    yield "## Generation and first-digit scores\n"
    yield ("Each language has 20 families and 80 prompts. Joint counts use families. "
           "First and exact count unconstrained greedy answers. Choice sums four-way "
           "first-digit credit after decoding, splitting ties. Joint choice requires "
           "four unique correct maxima. Retrieval counts prompts with both pages selected. "
           "Exposure counts prompts with the correct or an alternative leading digit "
           "on selected pages respectively. Margins are mean log odds against the "
           "alternative obtained by changing one operand. Loss and margins use nats.\n")
    yield "| Reader | Language | Mode | First | Exact | Joint | Choice | Joint choice | Retrieval | Exposure | First NLL | x margin | y margin |"
    yield "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    for arm, data in (("F1", f1), ("F2", f2)):
        for lang in ("all", *DOMAINS[:2]):
            for m in MODES:
                r = data["results"][lang][m]
                yield (f"| {arm} | {lang} | {m.replace('_', ' ')} | {r['first']} | {r['exact']} | "
                       f"{r['joint']} | {r['choice']:.3f} | {r['joint_choice']} | {r['both_pages']} | "
                       f"{r[PAGES[1]]} / {r[PAGES[2]]} | {r['first_nll']:.5g} | "
                       f"{r['x_margin']:+.5g} | {r['y_margin']:+.5g} |")
    yield "\n## Paired gains and 95% intervals\n"
    yield ("Positive favors the live reader on the left. Exact and choice use fractions. "
           "First-digit NLL gains are reductions. Both operand margins use left minus "
           "right. Sparse off also disables copying. Memory off retains the encoded prefix.\n")
    yield "| Comparison | Exact | Choice | First NLL | x margin | y margin |"
    yield "|---|---:|---:|---:|---:|---:|"
    rows = {"F2 vs F1": pair["paired_models"]}
    for arm, data in (("F1", f1), ("F2", f2)):
        for m in MODES[1:]:
            rows[f"{arm} vs {m.replace('_', ' ')}"] = data["paired_interventions"][m]
    for label, effects in rows.items():
        cells = []
        for k in OUTCOMES:
            lo, hi = effects[k]["interval"]
            cells.append(f"{effects[k]['gain']:+.5g} [{lo:+.5g}, {hi:+.5g}]")
        yield "| " + " | ".join([label, *cells]) + " |"
    yield ("\nThe replay uses 10,000 language-stratified whole-family draws at seed 2027, "
           "conditional on this reused development panel and training seed 42. No "
           "multiplicity correction. Zero-width intervals can reflect common failure. "
           "The public audit checks aggregate identities and gain arithmetic. Reproducing "
           "the interval endpoints requires private families. This diagnostic cannot "
           "select a model, establish general reasoning or demonstrate dependencies "
           "beyond 262,144 positions. H1 and H2 were outside scope.\n")
    yield ("[Design](DESIGN.md) · [F1](evidence/F1-11650.json) · [F2](evidence/F2-11650.json) "
           "· [Paired replay](evidence/paired-11650.json) "
           "· [F1 gates](../gate_margins/evidence/F1-11650.json) "
           "· [F2 gates](../gate_margins/evidence/F2-11650.json)")


def main():
    parser = ArgumentParser(description=__doc__)
    for key in ("f1", "f2", "pair", "boundary-f1", "boundary-f2"):
        parser.add_argument("--" + key, required=True)
    args = parser.parse_args()
    check(file_hash(HERE / "DESIGN.md") == DESIGN, "changed registration")
    docs = [read(HERE / "evidence" / f"{key}-11650.json", pin)
            for key, pin in (("F1", args.f1), ("F2", args.f2), ("paired", args.pair))]
    audit(*docs, boundary("F1", args.boundary_f1), boundary("F2", args.boundary_f2))
    print("\n".join(render(*docs)))


if __name__ == "__main__":
    main()
