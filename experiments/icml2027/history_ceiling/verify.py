"""Verify public ceilings, including cross-checks against prior public inventories."""

from hashlib import sha256
import json
from pathlib import Path

from . import HISTORY, WIDTH, demand, shortages

HERE = Path(__file__).resolve().parent


def verified():
    obj = json.loads((HERE / "summary.json").read_bytes())
    prior = HERE.parent / "parent_lengths"
    for folder, records in [(HERE, obj["method"]), (prior, obj["inputs"]["inventory"])]:
        for name, expected in records.items():
            demand(
                Path(name).name == name
                and sha256((folder / name).read_bytes()).hexdigest() == expected
            )
    ref = json.loads((prior / "opportunities.json").read_bytes())
    supply = json.loads((prior / "supply.json").read_bytes())
    seats = obj["quotas"]
    demand(
        obj["width"] == WIDTH
        and obj["ordinary_targets"] == WIDTH * 1536
        and sum(seats.values()) == 1536
        and obj["groups"] == 540
    )
    demand(
        seats
        == {
            d: g["windows"][str(WIDTH)]["slots"] for d, g in supply["by_domain"].items()
        }
    )

    def count(domain, k):
        group = supply["by_domain"][domain]["windows"][str(HISTORY)]
        return (
            group[
                {"all_groups": "raw", "other": "other_ceiling", "selected": "ordinary"}[
                    k
                ]
            ]
            if k in ("other", "all_groups", "selected")
            else ref["by_domain"][domain][
                {"assigned": "taken", "unused_suffix": "tail"}[k]
            ]["windows"][str(HISTORY)]["members"]
        )

    for t in (HISTORY, HISTORY + 1):
        data = obj["thresholds"][str(t)]
        r = data["maxima"]
        demand(
            set(r) == {"assigned", "selected", "unused_suffix", "other", "all_groups"}
        )
        demand(data["scheduled"] == dict(targets=68058 - (t - HISTORY) * 2, blocks=264))
        for name, table in r.items():
            demand(
                data["ideal_additions"][name]
                == shortages(table["disjoint"]["1"]["total"]["units"], 1536, t)
            )
            for mode in ("once", "disjoint"):
                for unit in (1, 256):
                    value = table[mode][str(unit)]
                    by = value["by_domain"]
                    demand(set(by) == set(seats))
                    demand(
                        value["total"]
                        == {
                            k: sum(e[k] for e in by.values())
                            for k in ("segments", "eligible_records", "units")
                        }
                    )
                    for d, e in by.items():
                        n = e["eligible_records"]
                        slots = e["segments"]
                        demand(0 <= n <= count(d, name) and n <= slots <= seats[d])
                        demand(slots <= e["units"] <= slots * ((WIDTH - t) // unit))
                        if mode == "once":
                            demand(
                                n == slots
                                and e["units"]
                                <= table["disjoint"][str(unit)]["by_domain"][d]["units"]
                            )
                        if unit == 256:
                            demand(
                                e["units"] * unit
                                <= table[mode]["1"]["by_domain"][d]["units"]
                            )
                        if name == "assigned":
                            demand(
                                value["total"]["units"]
                                == data["scheduled"][
                                    "blocks" if unit == 256 else "targets"
                                ]
                            )
                        if name == "all_groups":
                            # Quotas do not bind in this inventory. Additivity is a second check.
                            for k in e:
                                demand(
                                    e[k]
                                    == sum(
                                        r[other][mode][str(unit)]["by_domain"][d][k]
                                        for other in ("selected", "other")
                                    )
                                )
                        if (
                            name in ("assigned", "selected", "unused_suffix")
                            and t == HISTORY + 1
                        ):
                            base = ref["by_domain"][d][
                                {
                                    "assigned": "taken",
                                    "selected": "parent",
                                    "unused_suffix": "tail",
                                }[name]
                            ]
                            relaxed = base[
                                (
                                    "targets_past_262144"
                                    if unit == 1
                                    else "disjoint_256_after_262144"
                                )
                            ]
                            demand(e["units"] <= relaxed)
                            if base["windows"][str(WIDTH)]["members"] == 0:
                                demand(e["units"] == relaxed)
    return obj


def render(obj):
    n = obj["ordinary_targets"]
    r = obj["thresholds"][str(HISTORY + 1)]["maxima"]
    print(
        "| Inventory | Records | Targets, once | Targets, split | Share, split | Blocks, split |"
    )
    print("|---|---:|---:|---:|---:|---:|")
    for key, name in [
        ("assigned", "Scheduled portions"),
        ("selected", "Selected whole records"),
        ("unused_suffix", "Discarded suffixes only"),
        ("other", "Other lengths only"),
        ("all_groups", "All size-admitted lengths"),
    ]:
        item = r[key]
        val = item["disjoint"]["1"]["total"]
        targets = val["units"]
        once = item["once"]["1"]["total"]["units"]
        blocks = item["disjoint"]["256"]["total"]["units"]
        print(
            f'| {name} | {val["eligible_records"]:,} | {once:,} | {targets:,} | {100*targets/n:.5f}% | {blocks:,} |'
        )
    print()
    print(
        "| Domain | Ordinary slots | Scheduled targets | Selected ceiling | Group ceiling | Share of domain |"
    )
    print("|---|---:|---:|---:|---:|---:|")
    for d, name in [
        ("en", "English"),
        ("zh", "Chinese"),
        ("math", "Math"),
        ("qa", "QA"),
    ]:
        scheduled, selected, raw = [
            r[k]["disjoint"]["1"]["by_domain"][d]["units"]
            for k in ("assigned", "selected", "all_groups")
        ]
        slots = obj["quotas"][d]
        print(
            f"| {name} | {slots:,} | {scheduled:,} | {selected:,} | {raw:,} | {100*raw/(slots*WIDTH):.5f}% |"
        )
    print()
    print(
        "| Illustrative fraction | Targets required | Shortfall, all groups | Additional full rows at least |"
    )
    print("|---|---:|---:|---:|")
    for p in ("1", "5", "10"):
        need = obj["thresholds"][str(HISTORY + 1)]["ideal_additions"]["all_groups"][p]
        print(
            f'| {p}% | {need["targets"]:,} | {need["shortfall"]:,} | {need["extra_full_width_records_at_least"]:,} |'
        )


if __name__ == "__main__":
    render(verified())
