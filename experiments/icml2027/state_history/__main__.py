"""Render the pinned public clock comparison with optional combined study evidence."""

import argparse

from combined_effect import BASE
from state_three import FLOOR, ROSTERS, SEC
from state_three.__main__ import row, show

from . import analyze, scenarios
from .evidence import BOUNDARIES, FILES, STAGE


def render(report):
    rooms, clocks = report["hours"], report["clocks"]
    waves = scenarios(clocks)
    historical, illustrative = (waves[k][4:8] for k in ("Historical", "Illustrative"))
    extra = sum(w.t for w in historical)
    lines = [
        "# Historical billing gaps and student bookings",
        "",
        "This [sensitivity](README.md) uses eight H100s per reader. The graph study and "
        "any combined study are generated D2 observations at 131K only. "
        "All student costs and required rates below are conditional.",
        "",
        report["status"],
        "",
        f"Remaining H100-hours after closed charges and the {show(rooms['qr7'], 4)} QR7 "
        f"transfer reservation are {show(rooms['campaign'], 4)} overall, "
        f"{show(rooms['diagnose'], 4)} in diagnosis, {show(rooms['screen'], 4)} in screen, "
        f"{show(rooms['finalist'], 4)} in finalist and {show(rooms['reserve'], 4)} in reserve.",
        "",
        "## Four completed readers",
        "",
        f"Mean billed time beyond credited updates was **{show(extra / 60, 4)} worker "
        f"minutes per reader**, or {show(4 * extra / SEC, 4)} H100-hours across four. "
        "Seconds below are per eight-card worker. Min and max span F1, F2, H1 and H2.",
        "",
        row("Stop", "Mean bill", "Mean optimizer", "Mean gap", "Min gap", "Max gap",
            "Illustrative fixed"),
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for i, (stop, pairs) in enumerate(clocks.items()):
        gaps = [x - y for x, y in pairs]
        paid, optimizer = (sum(v) / len(pairs) for v in zip(*pairs))
        lines.append(row(stop, show(paid), show(optimizer), show(historical[i].t),
                         show(min(gaps)), show(max(gaps)), show(illustrative[i].t)))
    lines += [
        "",
        "The historical scenario carries forward each entire mean gap once. The "
        "illustrative scenario uses fixed allowances plus variable replay and overhead. "
        "Zero removes all overhead.",
        "",
        "## Common optimizer rates",
        "",
        "All rates are positions/s per reader. The 131K lower bound leaves the final 262K "
        "opening and slack available. Bills cover both widths. Fit includes all bookings "
        "with immediate settlement in the most favorable order. At that threshold, "
        "overhead is billed H100-hours outside credited updates. Spare seconds measure "
        "the smallest remaining room after the 45-second safety allowance. The round ceiling comes "
        "from 500 genuine optimizer H100-hours over all five widths.",
        "",
        row("Roster", "Scenario", "131K lower", "Bills", "Fit", "Overhead h", "Spare s",
            "Round ceiling"),
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for n, cases in report["uniform"].items():
        for label, v in cases.items():
            lines.append(row(ROSTERS[n], label, v["first"], v["bills"], v["booking"],
                             show(v["overhead"] / SEC) if v["overhead"] is not None else None,
                             show(v["spare"], 5) if v["spare"] is not None else None,
                             n * 10**10 // (SEC * FLOOR)))
    for name, q in report["rates"].items():
        lines += [
            "",
            f"## {name} D2 at {show(q, 4)} positions/s",
            "",
            "Fix D2 only for all 512 updates at 131K. The other stages use a common "
            "unknown rate. The final column is a separate stress test assuming all four "
            "students sustain the D2 rate at 131K. It gives seconds left for variable "
            "work in the first three 262K openings before booking the fourth.",
            "",
            row("Scenario", "Three fit", "Four fit", "Four at D2, seconds left"),
            "|---|---:|---:|---:|",
        ]
        costs = report["fixed"][name]
        for label, v in report["pressure"][name].items():
            lines.append(row(label, costs[3][label]["booking"], costs[4][label]["booking"],
                             show(v["seconds"])))
        v = report["pressure"][name]["Historical"]
        note = (
            "The historical gaps would exhaust that opening allowance even before "
            "paying for those three opening profiles."
            if v["rate"] is None
            else f"The historical gaps would require at least {v['rate']:,} positions/s "
            "for those three opening profiles on average."
        )
        lines.extend(["", note + " No 262K student rate has been measured here."])
    lines += [
        "",
        "No fit means these assumptions cannot cover the preferred uninterrupted "
        "bookings. Passing a bound grants no credit or authority. Smaller rosters "
        "change the research questions and need prior review.",
        "",
        "## Input SHA-256",
        "",
    ]
    pins = {"Stage": STAGE, "Boundary set": BOUNDARIES, "Graph timing": BASE["timing"]}
    lines.extend(f"- {k} `{h}`" for k, h in {**pins, **report["pins"]}.items())
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for field in FILES:
        parser.add_argument(f"--{field}")
        parser.add_argument(f"--{field}-sha256")
    print(render(analyze(**vars(parser.parse_args()))), end="")
