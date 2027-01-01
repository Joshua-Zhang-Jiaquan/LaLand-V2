"""Offline summary of label-free lookup and published development counts."""

from argparse import ArgumentParser
from . import (
    HERE,
    DESIGN,
    RELEASE,
    WIDTH,
    STEPS,
    LANGS,
    digest,
    geometry,
    need,
    validate_levels,
)
from restart_audit import read
from boundary_snapshot import pin


def load_windows(pins):
    need(set(pins) == set(map(str, STEPS)))
    inputs = {}
    for step in STEPS:
        p = HERE.parent / "window_gain" / "evidence" / f"windows-{step}.json"
        x = read(p, pins[str(step)])
        z = x["results"]["injected"]
        need(
            x["version"] == "cycle-four-window-gain-v1"
            and x["split"] == "development"
            and x["seed"] == 42
            and z["cap"] == WIDTH
            and pin(z["cases"])
        )
        need(set(z["arms"]) == {"F1", "F2", "H1", "H2"})
        for v in z["arms"].values():
            need(
                v["all"]["n"] == 40 and v["all"]["min_gap"] == geometry()["original"][0]
            )
            need(v["all"]["net"] == v["all"]["exact"] - v["all"]["removed"])
        inputs[step] = z
    need(inputs[11770]["cases"] == inputs[11778]["cases"])
    return inputs


def render(record):
    need(
        set(record)
        == {"protocol", "release", "split", "windows", "scores", "distances"}
    )
    need(
        digest(HERE / "DESIGN.md") == DESIGN == record["protocol"]
        and record["release"] == RELEASE
    )
    need(record["split"] == "development" and record["distances"] == geometry())
    windows = load_windows(record["windows"])
    levels = record["scores"]
    need(set(levels) == {"4096", "524288"})
    for row in levels.values():
        need(set(row) == {*LANGS, "all"})
        for tag, stats in row.items():
            validate_levels(stats, 40 if tag == "all" else 20)
        for k, v in row["all"].items():
            need(v == sum(row[lang][k] for lang in LANGS))

    yield "# Distance and a literal control on the 524K development panel\n"
    yield (
        "The **original** record ends 275,660 to 511,180 positions before the query. "
        "The added record with a new value for the same key ends **108** positions before it. "
        "The record for the unrelated key ends **236** positions before it. "
        "These are intervening token counts. An answer using the later record alone is a local answer.\n"
    )
    yield (
        "All conditions use the same 40 backgrounds. The rule scans for the last complete match "
        "to the final eight IDs and copies the next four. It knows both lengths. "
        "The 4K condition limits only this rule to 4,064 visible tokens. "
        "The original 32-token prediction block is excluded in each view.\n"
    )
    yield "| Method | Step | Original | Removed | Net | Latest | Stale | Other key |"
    yield "|---|---:|---:|---:|---:|---:|---:|---:|"

    def one(name, step, r):
        return (
            "| "
            + " | ".join(
                [
                    name,
                    step,
                    *(
                        str(r[k])
                        for k in (
                            "exact",
                            "removed",
                            "net",
                            "latest",
                            "stale",
                            "unrelated",
                        )
                    ),
                ]
            )
            + " |"
        )

    for width, name in (("4096", "Last match at 4K"), ("524288", "Last match at 524K")):
        yield one(name, "—", levels[width]["all"])
    for step in STEPS:
        for arm, v in sorted(windows[step]["arms"].items()):
            yield one(
                arm,
                f"[{step:,}](../window_gain/evidence/windows-{step}.json)",
                v["all"],
            )
    yield (
        "\nRemoved counts reproductions of the old value when it is absent. "
        "Net subtracts removed from original. Stale counts reproductions of the original "
        "after a second record has been added. Latest and stale do not exhaust possible outcomes.\n"
    )
    yield "| View | Abstained on original | Removed | Revised | Other key |"
    yield "|---|---:|---:|---:|---:|"
    for w in ("4096", "524288"):
        tot = levels[w]["all"]
        yield "| " + " | ".join(
            [
                f"{int(w):,}",
                *(
                    str(tot["skip_" + k])
                    for k in ("exact", "removed", "latest", "unrelated")
                ),
            ]
        ) + " |"
    yield (
        "\n[Protocol](DESIGN.md) · [Counts by language](audit.json). "
        "The rule is a format-specific check on training-side development probes. "
        "No confidence statement, architecture choice, general retrieval or speed claim follows. "
        "The primary and confirmation distance definitions differ."
    )


if __name__ == "__main__":
    p = ArgumentParser(allow_abbrev=False)
    p.add_argument("--sha256", required=True)
    print("\n".join(render(read(HERE / "audit.json", p.parse_args().sha256))))
