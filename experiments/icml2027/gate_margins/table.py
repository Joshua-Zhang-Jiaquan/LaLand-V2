"""Reconcile decision margins against the public checkpoint chain."""

from pathlib import Path
from boundary_snapshot import pin, read
from boundary_snapshot.report import report
from . import DOMAINS, RETRIEVAL, WIDTHS, EXTRA, check, number

HERE = Path(__file__).resolve().parent
TICKET = "8c8a47ad74b4774793579db94277efc160a8f7e95d2afef6a548078b6602a522"
BASE = {
    "F1": "506756c8e7d3a64c71f709130523bec08c84363390e3a621462bf3c311dd1410",
    "F2": "beb05deb7ad0a7613dfb9d54ca0c5e24a9e08479dc05200634bd875f15c55674",
    "H1": "98d297213e37344131af5f3f6e9b13de21af94b44b7c55161c87ce01af35a505",
    "H2": "63b67bf556ec5269ce637ec0b7e1a5a2d2d958a5ef023ef039b66109a88b5dcd",
}


def recompute(item, width, refs):
    check(
        item["width"] == width and set(item["domains"]) == set(DOMAINS),
        "width or domains",
    )
    failed = []
    for d in DOMAINS:
        x = item["domains"][d]
        scores = {s: v[d] for s, v in refs.items()}
        s = min(scores, key=scores.get)
        check(
            number(x["short"])
            and number(x["native16"])
            and number(x["reference_nll"])
            and x["reference"] == s
            and x["reference_nll"] == scores[s]
            and x["limit"] == scores[s] * 1.02
            and x["room"] == x["limit"] - x["short"],
            "reference or short loss",
        )
        if x["room"] < 0:
            failed.append(d + ".short")
        if d in RETRIEVAL:
            check(
                all(
                    type(x[k]) is int and 0 <= x[k] <= 20
                    for k in (
                        "region_hit",
                        "candidate_hit",
                        "shortlist_hit",
                        "hit",
                        "exact",
                        "removed",
                    )
                )
                and x["region_room"] == x["region_hit"] - 14
                and x["net"] == x["exact"] - x["removed"]
                and x["net_room"] == x["net"] - 2
                and type(x["min_gap"]) is int
                and x["min_gap"] > (262144 if width == 524288 else 0),
                "invalid retrieval",
            )
            if x["region_room"] < 0:
                failed.append(d + ".region")
            if x["net_room"] < 0:
                failed.append(d + ".net")
    check(
        item["failed"] == failed and item["passed"] is (not failed),
        "changed thresholds",
    )
    return not failed


def link(card, prior, records):
    n = card["step"]
    a = card["arm"]
    check(
        type(n) is int
        and n in WIDTHS
        and n > 8834
        and a in BASE
        and card["registration"] == TICKET
        and card["seed"] == 42
        and card["split"] == "development"
        and pin(card["chain"]),
        "unregistered gate",
    )
    ref = records[a, n]
    history = {s: prior[a, s] for s in WIDTHS if 8834 < s < n}
    prev = history[max(history)]["chain"] if history else BASE[a]
    hashes = card["reports"]
    check(
        card["previous"] == prev
        and card["chain"] != prev
        and all(x["passed"] for x in history.values())
        and all(pin(x) for x in hashes.values())
        and hashes[str(n)] == ref["sidecars"]["development"]
        and all(
            hashes[k] == v
            for x in history.values()
            for k, v in x["reports"].items()
            if k != "extra"
        ),
        "unlinked reports",
    )
    first = history.get(10882, card)["primary"]["domains"]
    refs = {8834: {d: first[d]["reference_nll"] for d in DOMAINS}}
    for s, x in history.items():
        refs[s] = {d: x["primary"]["domains"][d]["short"] for d in DOMAINS}
    ok = recompute(card["primary"], WIDTHS[n], refs)
    probe = n in EXTRA and ok
    check(
        (card["extra"] is not None) == probe
        and set(hashes)
        == ({str(s) for s in WIDTHS if s <= n} | ({"extra"} if probe else set()))
        and hashes.get("extra") == ref["sidecars"].get("extra"),
        "incorrect secondary probe",
    )
    if probe:
        ok = recompute(card["extra"], 131072, refs)
    check(ok is ref["reported_gate"] is card["passed"], "gate or receipt disagreement")


def load():
    records = report()
    decisions = {}
    for arm, n in sorted(records):
        if n not in WIDTHS:
            continue
        card = read(HERE / "evidence" / f"{arm}-{n}.json")
        check(card["arm"] == arm and card["step"] == n, "incorrect file")
        link(card, decisions, records)
        decisions[arm, n] = card
    return decisions


def display(cards):
    print("# Decisions at completed development boundaries\n")
    print(
        "These are development results at seed 42. Each language requires at least 14 of 20 correct regions and two more exact answers with the target present than after removal. Every domain’s 4K loss must be within 2% of its best earlier reference. The 65K and 262K boundaries also require a 131K check after a primary pass.\n"
    )
    print(
        "| Reader | Step | Decision | Width | Check | English region / net | Chinese region / net | Smallest 4K margin | Failures |"
    )
    print("|---|---:|---|---:|---|---:|---:|---:|---|")
    for (a, n), x in sorted(cards.items(), key=lambda t: t[0][::-1]):
        label = "Pass" if x["passed"] else "Hold"
        for k, name in (("primary", "Primary"), ("extra", "Additional")):
            m = x[k]
            if m is None:
                continue
            z = m["domains"]
            hits = [f"{z[t]['region_hit']} / {z[t]['net']:+d}" for t in RETRIEVAL]
            room = min(v["room"] for v in z.values())
            failures = ", ".join(m["failed"]) or "None"
            print(
                f'| [{a}](evidence/{a}-{n}.json) | {n:,} | {label} | {m["width"]:,} | {name} | {hits[0]} | {hits[1]} | {room:+.5f} | {failures} |'
            )
    print(
        "\nA positive margin means the 4K loss stayed below its ceiling. Decision refers to the full boundary. Additional probes share the preceding references. A pass allows hardware qualification for a longer stage when the run is eligible. It cannot demonstrate a natural long-document advantage or establish that the next job started."
    )


if __name__ == "__main__":
    display(load())
