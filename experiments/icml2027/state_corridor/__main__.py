"""Render the offline sensitivity report from pinned public ledgers."""

from . import CASES_USED, EXPOSURE, F, SEC, balances, bounds, ceil, threshold


def table(title, headers, rows):
    print("## " + title + "\n")
    print("| " + " | ".join(headers) + " |")
    print("|---|" + "---:|" * (len(headers) - 1))
    for row in rows:
        print("| " + " | ".join(f"{x:,}" if type(x) is int else x for x in row) + " |")
    print()


def report():
    room = balances()
    print("# Conditional bounds for 10B positions per student\n")
    print("Rates count positions per second across eight H100s. Hours count H100-hours.")
    print("Four students are the proposed comparison. Two require a revised review.")
    print("See [derivation and assumptions](README.md).\n")
    print(f"The failed diagnostic charged {float(room['diagnostic_cost']):.4f} hours once.")
    print(f"QR7 retains {float(room['qr7_hold']):,.4f} hours in holds.\n")
    table("Room after the first failed diagnostic", ["Pool", "Hours"],
          [(k, f"{float(room[k]):,.4f}") for k in
           ("diagnose", "screen", "finalist", "reserve", "campaign")])

    rates, credits, last, split = [], [], [], []
    for case in CASES_USED:
        for n in (4, 2):
            tag = [case.replace("_", " "), n]
            r = room["finalist"]
            b = bounds(n, case, room)
            rates.append(tag + [b["early_rate"], b["billed_rate"], threshold(n, case, r),
                                threshold(n, case, r, preferred=True),
                                threshold(n, case, r - 4)])
            credits.append(tag + [f"{float(x):.3f}" for x in
                                  (b["screen"], b["finalist"], b["need"],
                                   bounds(n, case, room, 4)["need"])])
            last.append(tag + [b["open_rate"], b["open_cushion"], b["mean_max"],
                               b["profile_max"], f"{float(b['cap_57']):.3f}"])
            if case == "illustrative":
                a, anchor = (120000, 100000) if n == 2 else (240000, 250000)
                early = ceil(EXPOSURE[65536] / (b["screen"] * SEC / n - F(EXPOSURE[16384], a)))
                split.append([n, a, early, anchor, threshold(n, case, r, anchor=anchor),
                              threshold(n, case, r, ratio=F(4, 5))])

    table("Minimum rates for screen and equal-rate middle widths",
          ["Overhead", "Students", "Screen mean", "Middle bills only", "Fit holds",
           "Preferred holds", "Fit after 4 h redo"], rates)
    table("Illustrative width splits with fit holds",
          ["Students", "Given 16K", "Min 65K", "Given 131K", "Min 262K",
           "Min 131K if 262K takes 25% longer per position"], split)
    table("Upper credit bounds and remaining minimum credit in hours",
          ["Overhead", "Students", "Screen max", "Middle max", "524K needed",
           "524K needed after 4 h redo"], credits)
    table("524K qualification and floor constraints",
          ["Overhead", "Students", "Opening min", "Min with 10% cushion", "Mean max",
           "Profile max with variable tail", "Round hours max at 57K opening"], last)
    print("All thresholds use exact arithmetic before rounding. Displayed hours are rounded.")


if __name__ == "__main__":
    report()
