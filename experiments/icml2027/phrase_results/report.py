"""Verify crossed retrieval counts without private fits, raw IDs or model weights."""

from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCREENS = HERE.parents[2] / "results/icml2027/screens"
DIGEST = "bb6fbaa13d726512b250dd55aa90aa4737762c501d999b6bf480165a86ac604e"
SOURCE = "ae2da5c2e4bd702103cc7441a1a876d4544cd645842d5fe6664e55c05b7d3831"
ARMS = ("P0R0", "P0R1", "P1R0", "P1R1")
CONTEXTS = ("short", "neutral", "crowded")


def need(ok):
    if not ok:
        raise ValueError("inconsistent phrase evidence")


def load():
    raw = (SCREENS / "phrase.json").read_bytes()
    need(sha256(raw).hexdigest() == DIGEST)
    data = json.loads(raw)
    verify(data)
    return data


def _pair(before, after, change):
    a, b = change["gains"], change["losses"]
    need(
        type(a) is type(b) is int
        and min(a, b) >= 0
        and a <= min(after, 720 - before)
        and b <= min(before, 720 - after)
        and a - b == after - before
        and change["delta"] == (after - before) / 720
        and change["n"] == 720
    )


def _counts(c, k):
    need(
        c["n"] == 720
        and c["full"] + c["partial"] + c["abstain"] == 720
        and c["bank_changed"] <= c["accepted"] <= c["full"]
        and all(
            type(v) is int and 0 <= v <= 720
            for name, v in c.items()
            if name != "exact_given_accept"
        )
    )
    if k.startswith("missing"):
        need(
            c["full"] == c["unsupported_full"]
            and c["accepted"] == c["unsupported_accepted"]
            and c["exact_given_accept"] is None
        )
        return
    need(
        c["address_exact"] == c["correct_with_support"] + c["correct_without_support"]
        and c["support_complete"] == c["correct_with_support"] + c["wrong_address"]
        and c["protected"] == c["route_complete"] == 720 - c["missed_route"]
        and c["support_complete"] + c["discarded_support"] == c["protected"]
        and c["accepted_exact"] + c["accepted_wrong"] == c["accepted"]
        and c["accepted_exact"] <= c["address_exact"] <= c["full"]
        and abs(c["joint"] - c["lexical"]) <= c["bank_changed"]
        and c["lexical"] <= c["lexical_reply"]
        and c["exact_given_accept"]
        == (c["accepted_exact"] / c["accepted"] if c["accepted"] else None)
    )
    if k != "indirect":
        need(c["protected"] == c["reply_first"] + c["reply_second"])
    if k in ("revision", "stale_first"):
        need(
            c["stale_address"] <= c["full"] - c["address_exact"]
            and c["stale_accepted"] <= min(c["stale_address"], c["accepted_wrong"])
        )


def _work(ctx, cells):
    n = 5040
    for a, w in cells.items():
        need(
            w["cases"] == n
            and w["lexical_bytes"] == n * (2 << 20)
            and w["bridge_bytes"] == n * (6 << 20)
            and w["allocated_raw_bytes"] == n * (2 << 20)
            and w["used_raw_bytes"] == n * 4 * (4064 if ctx == "short" else 16352)
            and w["verification_pairs"] == int(a[3]) * 81 * w["candidates"]
            and w["count_reads"] <= 30 * n
            and w["staged_pages"] >= w["candidates"] + 4 * n
        )
        b = cells["P0R0"]
        need(
            w["posting_slots"] == b["posting_slots"] - 7 * n * int(a[1])
            and w["count_reads"] == b["count_reads"]
            and w["bridge_updates"] == b["bridge_updates"]
        )
        other = cells[a[:3] + "0"]
        need(all(w[key] == other[key] for key in w if key != "verification_pairs"))


def verify(data):
    s = data["source"]
    need(
        sha256((json.dumps(s, sort_keys=True, separators=(",", ":")) + "\n").encode()).hexdigest()
        == SOURCE
        and data["proof"] == "0c75333c50acbbc8fba96dac4ba3b24ff81a7763a896e8df9164aef77a3c86ed"
    )
    r = data["results"]
    original = (SCREENS / "layout-panel.json").read_bytes()
    need(sha256(original).hexdigest() == s["parent"])
    old = json.loads(original)["methods"]["protected_selected"]["conditions"]
    need(set(r["counts"]) == set(old) and set(r["work"]) == set(CONTEXTS))
    for k, panels in r["counts"].items():
        need(set(panels) == set(CONTEXTS))
        for cells in panels.values():
            need(tuple(cells) == ARMS)
            for c in cells.values():
                _counts(c, k)
        need(all(panels["short"]["P0R0"][m] == n for m, n in old[k]["counts"].items()))
    for ctx, cells in r["work"].items():
        _work(ctx, cells)
    for task in ("direct", "indirect"):
        for name, effect in r["effects"][task].items():

            def numbers(ctx):
                return [r["counts"][task][ctx][a][name] for a in ARMS]

            x, y, z = (numbers(c) for c in CONTEXTS)
            for j, a in enumerate(ARMS):
                _pair(x[j], y[j], effect["neutral_minus_short"][a])
                _pair(y[j], z[j], effect["crowded_minus_neutral"][a])
            for j, k in enumerate(("ranking", "posting", "both"), 1):
                _pair(z[0], z[j], effect["crowded"][k])
            need(effect["crowded"]["interaction"] == (z[3] - z[2] - z[1] + z[0]) / 720)
    primary = r["primary"]
    _pair(0, 720, primary)
    need(
        primary["ci95"] == [1.0, 1.0]
        and primary["draws"] == 10000
        and primary["families"] == 16
        and primary["seed"] == 20261230
        and r["consider_natural_followup"] is True
    )
    _pair(720, 720, r["neutral"])
    for ctx, cells in r["counts"]["direct"].items():
        for a, c in cells.items():
            need(c["lexical"] == 720 * int(ctx != "crowded" or a[1] == "1"))


if __name__ == "__main__":
    load()
    print("Verified 84 condition totals, paired effects, resource totals and the frozen receipt.")
