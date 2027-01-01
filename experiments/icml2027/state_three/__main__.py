"""Render a deterministic conditional analysis from public aggregates."""

import argparse
import re
from decimal import Decimal
from fractions import Fraction as F

from . import ROSTERS, SCENARIOS, SEC, bounds, middle, opening, previous_rate

LABELS = dict(zip(SCENARIOS, ("Ideal", "Illustrative", "Higher")))


def decimal_rate(text):
    if not re.fullmatch(r"[0-9]{1,12}(?:\.[0-9]{1,12})?", text) or F(text) <= 0:
        raise argparse.ArgumentTypeError("expected a positive decimal positions/s rate")
    return F(text)


def show(value, digits=3):
    return f"{Decimal(value.numerator) / value.denominator:,.{digits}f}"


def row(*fields):
    return "| " + " | ".join(
        "No fit" if v is None else f"{v:,}" if type(v) is int else v for v in fields
    ) + " |"


def render(d2=None):
    room = opening()
    x = {(c, n): bounds(n, c) for c in SCENARIOS for n in ROSTERS}
    y = x["illustrative", 3]
    anchor = "Caller scenario" if d2 is not None else "Earlier generated D2 control"
    q = d2 if d2 is not None else previous_rate()
    label = show(q, 4) if d2 is None else show(q, 12).rstrip("0").rstrip(".")
    lines = [
        "# Would a three-student comparison fit?",
        "",
        "Eight H100s per student, 10B positions each. Hours are H100-hours. "
        "Rates are positions/s per eight-card worker. [Assumptions and scope](README.md).",
        "",
        f"At 57,000 positions/s for each 524K opening, the illustrative three-student "
        f"upper bound is **{show(y['cap'])} credited hours** against a 500-hour floor. "
        "The model allows the final eight updates to run at another speed. "
        f"Changing only screen overhead would require at most {show(y['fixed_limit'])} "
        "fixed minutes per student on average, down from 89.",
        "",
        "## Public balances through the component study",
        "",
        f"Screen {show(room['screen']/SEC, 4)}, finalist {show(room['finalist']/SEC, 4)}, "
        f"reserve {show(room['reserve']/SEC, 4)}. Campaign room is "
        f"{show(room['campaign']/SEC, 4)} after retaining QR7 transfer holds of "
        f"{show(room['qr7']/SEC, 4)} once. Diagnosis has {show(room['diagnose']/SEC, 4)} left. "
        f"Both graph studies at their limits would use {show(F(room['graph'], SEC), 0)} "
        "of diagnosis and campaign room, with no change to these training pools.",
        "",
        "## Necessary rates and uninterrupted bookings",
        "",
        "Screen mean uses a relaxed overhead multiplier. The 131K column allows "
        "all earlier 262K costs to vanish before the last 300-minute booking. "
        "Bills and fit columns use a common rate within the indicated pool. "
        "Whole-round maximum is the upper bound on the harmonic mean imposed "
        "by the optimizer floor, rounded down.",
        "",
        row("Cost", "Roster", "Screen mean", "Screen fit", "131K", "Middle bills",
            "Middle fit", "Round max"),
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for (c, n), r in x.items():
        m = middle(n, c)
        lines.append(row(LABELS[c], ROSTERS[n], r["early"], r["early_fit"], m["first"],
                         m["bills"], m["booking"], r["round_max"]))
    lines += [
        "",
        "## Fix D2 only at 131K",
        "",
        f"{anchor} sensitivity at **{label}**. Assume that rate holds for all "
        "512 D2 updates at this width. Other 131K gives a necessary peer rate. "
        "The last two columns apply one rate to all remaining 131K and 262K stages. "
        "These are conditional thresholds. No new student timing enters the calculation.",
        "",
        row("Cost", "Roster", "Other 131K", "Remaining bills", "Remaining fit"),
        "|---|---|---:|---:|---:|",
    ]
    for c in SCENARIOS:
        for n in (3, 4):
            m = middle(n, c, q)
            lines.append(row(LABELS[c], ROSTERS[n], m["first"], m["bills"], m["booking"]))
    lines += [
        "",
        "## Upper limits on genuine credit",
        "",
        "The first two caps and 524K requirement are hours. Opening and profile "
        "bounds are rates. The last columns compare total hours at a 57K opening "
        "with the earlier relaxed screen and with fixed screen costs and replay. "
        "An opening minimum above the profile maximum rules out the model.",
        "",
        row("Cost", "Students", "Screen cap", "Middle cap", "524K needed", "Opening min",
            "With 10% margin", "524K mean max", "Profile max", "57K relaxed", "57K counted"),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for (c, n), r in x.items():
        lines.append(row(LABELS[c], n, show(r["screen"]), show(r["finalist"]), show(r["need"]),
                         r["opening"], r["cushion"], r["mean_max"], r["profile_max"],
                         show(r["loose"]), show(r["cap"])))
    lines += [
        "",
        "The bounds are separate. Clearing one cannot establish joint feasibility, "
        "quality or approval. Reduced rosters require prospective review.",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--d2-rate", type=decimal_rate, help="conditional 131K positions/s")
    print(render(parser.parse_args().d2_rate), end="")
