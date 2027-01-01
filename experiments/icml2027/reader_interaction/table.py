"""Verify and display the checked joint development aggregates with the standard library."""

from .checks import PANELS, PINS, STAGES, read, validate

FINGERPRINTS = {
    10882: "6405e0aa4acf39133d6e1487da74bdbb25368a98d1a6fbc77085399f3e18966f",
    11394: "cc391043fb6e394196e03f31b3dfe503c94c2a76531e3c674eb5a4b59fae5096",
    11650: "40883437d5f12b5341be1936f3ea86a916515206cc015a9f23d2a68deb6470cf",
    11778: "8f1e7baf0ef16e882ca8a0906170fb7125aa43283714164429d54d54547a0dea",
}
FINAL = (
    "c857979a45f67b4481f128c1c52814d31277ed89f51447bf7937975bd0d67776",
    "23ca5bcf215b0d72264bf07d9a9b80f01e761390e5083dbdf0033bc1a002439d",
)
PANELS_MD = {"ordinary": "Ordinary 16K text", "constructed": "Packed histories",
             "revision": "Revised answers"}
NAMES = {"short": "4K", "full": "Full", "gain": "Extra gain",
         "latest": "Latest", "avoid_stale": "Avoid stale"}


def verified():
    result = {}
    for step, sha in FINGERPRINTS.items():
        d = read(f"reader_interaction/evidence/step-{step}.json", sha)
        pins = PINS[step] if step in PINS else FINAL
        result[step] = validate(d, step, *pins)
    return result


def render(records):
    lines = [
        "# Effects of a second read on the same development cases", "",
        "[Definitions and interval families](DESIGN.md) · [Interpretation](README.md)", "",
        "Higher is better. Flat compares F2 with F1. H/L compares H2 with H1. "
        "The interaction subtracts the flat effect from the H/L effect. "
        "The last two columns average each factor over both levels of the other factor.",
        "",
        "Brackets give approximate simultaneous 95% bands within each panel and training stage. "
        "They cover five contrasts over three language outcomes or two revision outcomes. "
        "The linked files include the marginal percentile intervals, variability and stratum means. "
        "These intervals describe a single seed on development data.",
    ]
    for panel, fields in PANELS.items():
        language = panel != "revision"
        scale, precision = (1, 5) if language else (100, 1)
        lines.extend(["", "## " + PANELS_MD[panel], ""])
        if language:
            full = "16,384 positions" if panel == "ordinary" else "the stated training width"
            lines.append(f"Nats saved per target. Full uses {full}. "
                         "Extra gain is full minus 4K on the same last 256 targets.")
        else:
            lines.append("Percentage points on 40 histories. An answer can match neither value.")
        lines.extend(["", "| Training width | Score | Flat | H/L | Interaction | Architecture | Query |",
                      "|---:|---|---:|---:|---:|---:|---:|"])
        for step, record in records.items():
            n = STAGES[step][1]
            width = f"[{n:,}](evidence/step-{step}.json)"
            for field in fields:
                cells = [width, NAMES[field]]
                for key in ("flat", "hierarchy", "interaction", "architecture", "query"):
                    v = record[panel]["outcomes"][field][key]
                    a, b, c = (f"{scale*x:+.{precision}f}" for x in
                               (v["mean"], *v["simultaneous95"]))
                    cells.append(f"{a} [{b}, {c}]")
                lines.append("| " + " | ".join(cells) + " |")
    lines.extend(["", "## Simultaneous interval multipliers", "",
                  "| Training width | Ordinary | Packed | Revision |", "|---:|---:|---:|---:|"])
    for step, record in records.items():
        col = [f"{STAGES[step][1]:,}"] + [f"{record[k]['critical']:.4f}" for k in PANELS]
        lines.append("| " + " | ".join(col) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    print(render(verified()), end="")
