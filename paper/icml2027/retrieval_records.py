"""Check the guarded passage and matched selection results on their own panels."""

from hashlib import sha256
import json
from math import fsum, log

import archive_records as archive
from archive_records import DOMAINS, GROUPS, N, close, count
from cycle_four_records import BASE, ROOT, need

TEX = ROOT / "results/retrieval.tex"
TEMPLATE = ROOT / "retrieval_template.tex"
TRUST = "passage_trust/DESIGN.md"
PLAN = "passage_overlap/DESIGN.md"
OVERLAP = "passage_overlap/result.json"
CROSSED = archive.PRIOR
SOURCES = {
    TRUST: "a067d3df3b45de108071363a1f6b949a01a00240181ee535b97a3bedf3d2ea2b",
    "passage_trust/ordinary.json": "9f8a26814bbfce57f0a932e5780786d270468d662a125ba632d6168da4a49f4d",
    "passage_trust/packed.json": "a03fe28bae979d2ee8eb2c94a86e8478841e1ffe71844f2fc00c806efce3c8b3",
    PLAN: "c38e5105a47c35088a70ee8d3bcd2d34dce5569a4c9d573e6f1ce0be2e4c51e6",
    OVERLAP: "0fd09a4c312ecf0dcb69c7e31852569b99ed07781f3bb36dafb537119363ea22",
}
SHARED_PINS = {
    CROSSED: archive.SOURCES[CROSSED],
    "vote_state/ordinary.json": "7a206aaa626f2cdd9c4cb1029419e19ef1efb86a788faf7c7c6a508223c29633",
    "vote_state/packed.json": "3c6b1b9d030cc0e1c3e0161619d75f12c7a41a9cdad5934b0a3189fbcbea4e60",
    "passage_read/ordinary.json": "af2a4064b435243f88d0c08d49a13ca563ee469c5d093d3593e15ec4af3d2fe3",
    "passage_read/packed.json": "c117713a96db336e942e5177a52b621cfb4836f1afe76ca3feadd65ee378b96e",
}
SHARED = set(SHARED_PINS)
PANELS = {"ordinary": (16384, 12288, 30, ("english", "chinese", "math", "qa")),
          "packed": (524288, 258048, 10, ("english", "chinese"))}
CONTROLS = "safe rotate donor recent exchange native flat read plain all prefix prior".split()
OPERATIONS = "guard rotate donor exchange plain all prefix prior".split()
BASES = ("C4_16", "RL", "RA")
ARMS = ("base", "select", "rotate", "pool", "bag", "stop")
PAIRS = (("base", "select"), ("rotate", "select"), ("pool", "select"),
         ("bag", "select"), ("select", "stop"))
ORDER = [(k, a, b) for k in BASES for a, b in PAIRS] + [
    ("difference", "C4_16", "RL"), ("difference", "RL", "RA")]
# Under complete misses each positive rate loses a factor of (1-r) per step.
# Stop before its combined likelihood falls below the zero-rate likelihood.
CUTOFF = next(i for i in range(1, 257) if sum(k**i for k in (127, 124, 112)) < 128**i) - 1


def load():
    data = {}
    for name, pin in (SOURCES | SHARED_PINS).items():
        raw = (BASE / name).read_bytes()
        need(sha256(raw).hexdigest() == pin)
        data[name] = json.loads(raw) if name.endswith(".json") else raw.decode()
    return data


def check_flags(actual, expected):
    need(actual.keys() == expected.keys() and all(actual[k] is v for k, v in expected.items()))


def bound(audit, limit, base, current):
    need(0 <= audit["maximum"] <= 1.e-9 and 0 <= audit["peak"] <= log(limit) + 1.e-9
         and base.keys() == current.keys()
         and max(current[d] - base[d] for d in base) <= audit["peak"] / 256 + 1.e-9)


def check_band(e, critical, n, paired):
    scale = e["scale" if paired else "sd"]
    low, high = e["band" if paired else "simultaneous"]
    radius = critical * scale
    need(critical > 0 and scale > 0 and low == e["mean"] - radius and high == e["mean"] + radius)
    signs = ("better", "worse", "ties") if paired else ("wins", "losses", "ties")
    need(sum(count(e[k], n) for k in signs) == n and e["pointwise"][0] <= e["pointwise"][1])
    if paired:
        removed = min(3, e["better"])
        need(e["removed"] == removed and e["trimmed"] <= e["mean"] + 1.e-12
             and (removed or abs(e["trimmed"] - e["mean"]) < 1.e-12)
             and (e["better"] > removed or e["trimmed"] <= 1.e-12))
    else:
        need(e["descriptive"] is False)


def guard_decisions(e):
    def clears(k, floor=0.):
        row = e[k]
        return row["scale"] > 0 and row["band"][0] > floor and row["trimmed"] > floor

    association = all(map(clears, ("safe", "rotate", "donor"))) and e["safe"]["mean"] >= .002
    distance = clears("recent") and clears("exchange")
    retain = clears("read", -.002) and clears("flat", -.002)
    return dict(association=association, distance=distance, retain=retain,
                advance=association and distance and retain, shield=clears("plain"), budget=clears("all"))


def guard_work(data, earlier, vote):
    """Check attempted lookups including misses and verify each policy's own bound."""
    h, proof, s = data["source"], data["evidence"], data["comparison"]
    n = h["targets"]
    work = proof["work"]
    old = earlier["evidence"]["work"]
    need(work.keys() == proof["checks"].keys() == set(OPERATIONS)
         and proof["index_bytes"] == old["index_bytes"] == 248070 * 10 + 512 * h["blocks"]
         and CUTOFF == 41 and work["prefix"]["reads"] == n // 256 * CUTOFF
         and work["all"] == work["prior"] and work["prior"]["reads"] == old["retrieved"] == n
         and work["prior"]["atoms"] == old["atoms"] and work["prior"]["blocks"] == old["blocks"])
    for k, w in work.items():
        attempts, halted = count(w["reads"], n), count(w["stopped"], n // 256)
        hits = count(w["hits"], attempts)
        blocks = count(w["blocks"], 4 * hits)
        need(halted <= n - attempts <= (256 - CUTOFF) * halted
             and hits <= blocks <= count(w["votes"], 512 * hits)
             and w["value_tokens"] == 128 * blocks and hits <= count(w["atoms"], w["value_tokens"]))
        base = vote["levels"]["exchange_safe" if k == "exchange" else "safe"]
        bound(proof["checks"][k], 4 if k == "all" else 2, base["by_domain"],
              s["levels"][k]["by_domain"])
    guard = work["guard"]
    need(guard["blocks"] == 4 * guard["reads"] and old["blocks"] == 4 * n)
    enough = 4 * guard["reads"] <= 3 * n and 4 * guard["value_tokens"] <= 3 * old["blocks"] * 128
    need(proof["efficient"] is enough and enough and not s["decisions"]["advance"])
    parts = proof["parts"]
    need(sum(x["reads"] for x in parts.values()) == guard["reads"]
         and all(x["count"] == earlier["evidence"]["parts"][name]["count"] >= x["reads"]
                 for name, x in parts.items()))
    close(fsum(x["contribution"] for x in parts.values()), s["effects"]["safe"]["mean"])


def guard(d, panel):
    width, opening, pairs, domains = PANELS[panel]
    data = d[f"passage_trust/{panel}.json"]
    old, prior = f"passage_read/{panel}.json", f"vote_state/{panel}.json"
    earlier, vote = d[old], d[prior]
    h, s = data["source"], data["comparison"]
    need(h == dict(earlier["source"], version="passage-trust-v1", parent=SHARED_PINS[old],
                   design=SOURCES[TRUST], implementation=h["implementation"])
         and earlier["source"]["parent"] == SHARED_PINS[prior] and h["panel"] == panel
         and h["width"] == width and h["opening"] == opening == 256 * h["blocks"]
         and h["minimum_lag"] == width - opening - 255 and h["gap"] == 16 and h["key_size"] == 128
         and h["model"] == "F2" and h["step"] == 11778 and h["seed"] == 42 and h["draws"] == 10000
         and h["domains"] == list(domains) and h["pairs"] == pairs * len(domains)
         and h["targets"] == 512 * h["pairs"] and 0 <= s["resample_error"] < 1.e-12)
    levels, e = s["levels"], s["effects"]
    need(levels.keys() == {"guard", *CONTROLS} and e.keys() == set(CONTROLS))
    for k in ("read", "flat", "safe", "recent", "native"):
        need(levels[k] == earlier["comparison"]["levels"][k])
    need(levels["safe"] == vote["levels"]["safe"])
    for level in levels.values():
        need(set(level["by_domain"]) == set(domains))
        close(level["mean"], fsum(level["by_domain"].values()) / len(domains))
    for name, item in e.items():
        close(item["mean"], levels[name]["mean"] - levels["guard"]["mean"])
        need(set(item["by_domain"]) == set(domains))
        for domain in domains:
            close(item["by_domain"][domain], levels[name]["by_domain"][domain]
                  - levels["guard"]["by_domain"][domain])
        check_band(item, s["critical"], h["pairs"], True)
    check_flags(s["decisions"], guard_decisions(e))
    ordinary = panel == "ordinary"
    check_flags(s["decisions"], dict(association=False, distance=ordinary, retain=not ordinary,
                                    advance=False, shield=False, budget=not ordinary))
    need(e["prior"]["band"][1] < 0 and e["rotate"]["band"][0] < 0 < e["rotate"]["band"][1])
    if ordinary:
        need(e["safe"]["band"][0] > 0 and all(e[k]["band"][0] < -.002 < e[k]["trimmed"]
                                              for k in ("read", "flat")))
    else:
        need(e["safe"]["band"][1] < 0 and all(e[k]["mean"] > 0 > e[k]["trimmed"]
                                              for k in ("recent", "exchange")))
    guard_work(data, earlier, vote)
    return data


def overlap_decisions(rows, reads):
    first, last = rows[0], rows[-1]
    selection = first["mean"] >= .002 and all(not e["descriptive"] and e["simultaneous"][0] > 0
                                               for e in rows[:4])
    excluded = not first["descriptive"] and first["simultaneous"][1] < .002
    retention = not last["descriptive"] and last["simultaneous"][0] > -.002
    work = 4 * reads <= 3 * N
    return dict(selection=selection, excluded=excluded, retention=retention,
                work=work, stopped=selection and retention and work)


def overlap(d):
    """Use the shifted 64-history controls exclusively for these comparisons."""
    data, old = d[OVERLAP], d[CROSSED]
    h, witness, s = data["source"], data["witness"], data["comparison"]
    need(h["version"] == "passage-overlap-v1" and h["design"] == SOURCES[PLAN]
         and h["parent"] == SHARED_PINS[CROSSED] and h["setting"] == "mid"
         and h["bases"] == list(BASES) and (h["history"], h["neural"], h["suffix"]) == (16384, 4096, 256)
         and h["seed"] == 42 and h["model"] == "F2" and h["step"] == 11778
         and h["mode"] == "development" and h["positions"] == 10**10
         and all(h[k] == old[k] for k in ("model", "step", "seed", "mode", "positions", "source", "inputs"))
         and all(witness[k] == h[k] == old[k] for k in ("panel_digest", "linked_targets"))
         and witness["records"] == witness["replayed"] == s["documents"] == 64
         and s["targets"] == N and s["seed"] == 177313 and s["draws"] == 20000
         and 0 <= s["count_error"] <= 1.e-9 and not s["interactions"])
    parent = old["outcomes"]["mid"]
    prior = {row["path"]: row for row in parent["losses"]}
    keys = [(b, k) for b in BASES for k in ARMS]
    need([(r["anchor"], r["arm"]) for r in s["losses"]] == keys)
    levels = dict(zip(keys, s["losses"], strict=True))
    for (b, k), value in levels.items():
        need(value["domains"].keys() == set(DOMAINS))
        close(value["mean"], fsum(value["domains"].values()) / 4)
        if k == "base":
            need(all(value[f] == prior[b][f] for f in ("mean", "domains")))
        else:
            bound(s["numeric"][b + "/" + k], 2 if k == "stop" else 4,
                  levels[b, "base"]["domains"], value["domains"])

    w = s["work"]
    edits = (0, 15, 16, 31, 32, 123, 255)
    need(w["edits"] == len(edits) and w["prefixes"] == sum(p + 1 for p in edits)
         and w["reads"] == w["occupied"] == N and w["blocks"] == 4 * N
         and w["blocks"] <= w["votes"] <= N * 512 and N <= w["atoms"] <= w["blocks"] * 128
         and 0 <= w["changed"] <= N and 64 <= w["pool"] <= 64 * 6144
         and w["pool"] <= w["bag"] <= 64 * 12288)
    need([(e["anchor"], e["left"], e["right"]) for e in s["effects"]] == ORDER)
    effects = dict(zip(ORDER, s["effects"], strict=True))
    for (b, left, right), e in effects.items():
        if b == "difference":
            a, z = effects[left, "base", "select"], effects[right, "base", "select"]
        else:
            a, z = levels[b, left], levels[b, right]
        close(e["mean"], a["mean"] - z["mean"])
        for domain in DOMAINS:
            close(e["domains"][domain], a["domains"][domain] - z["domains"][domain])
        check_band(e, s["critical"], 64, False)
    for b in BASES:
        stop = w["stops"][b]
        need(CUTOFF * 64 <= stop["reads"] <= N and stop["blocks"] == 4 * stop["reads"])
        parts = s["groups"][b]
        need(parts.keys() == set(GROUPS) and sum(x["targets"] for x in parts.values()) == N
             and all(parts[g]["targets"] == parent["effects"][0]["groups"][g]["targets"] for g in GROUPS))
        close(fsum(x["contribution"] for x in parts.values()), effects[b, "base", "select"]["mean"])
        rows = [effects[b, a, z] for a, z in PAIRS]
        check_flags(s["decisions"][b], overlap_decisions(rows, stop["reads"]))
        check_flags(s["decisions"][b], dict(selection=False, excluded=b == "RA",
                                            retention=b != "C4_16", work=True, stopped=False))
        need((b == "RA" or rows[0]["simultaneous"][0] < 0 < rows[0]["simultaneous"][1])
             and all(row["simultaneous"][0] < 0 < row["simultaneous"][1] for row in rows[1:4])
             and all(row["mean"] < 0 for row in rows[2:4]))
    need(effects["difference", "C4_16", "RL"]["simultaneous"][0] > 0
         and effects["difference", "RL", "RA"]["simultaneous"][0] < 0
         < effects["difference", "RL", "RA"]["simultaneous"][1]
         and effects["RA", "base", "select"]["simultaneous"][1] < 0
         and effects["RA", "select", "stop"]["simultaneous"][0] > 0
         and levels["RA", "stop"]["mean"] > levels["RA", "base"]["mean"])
    return levels, effects


def validate(d):
    pins = SOURCES | SHARED_PINS
    need(d.keys() == pins.keys())
    guarded = {panel: guard(d, panel) for panel in PANELS}
    levels, effects = overlap(d)
    # Trims, bootstrap scales, stopping counts and prefix maxima require pinned records.
    for key, pin in pins.items():
        style = dict(separators=(",", ":")) if key == CROSSED else dict(indent=2)
        obj = d[key]
        raw = obj if type(obj) is str else json.dumps(obj, sort_keys=True, allow_nan=False, **style) + "\n"
        need(sha256(raw.encode()).hexdigest() == pin)
    return guarded, levels, effects


def render(d):
    panels, levels, effects = validate(d)

    def cells(e):
        lo, hi = e["band" if "band" in e else "simultaneous"]
        return rf"\({e['mean']:+.6f}\) & \([{lo:+.6f},{hi:+.6f}]\)"

    values = dict(CUTOFF=CUTOFF, BOUND=f"{log(2)/256:.6f}")
    rows = []
    for k, label in (("safe", "Safe"), ("rotate", "Rotate"), ("donor", "Donor"),
                     ("recent", "Crop"), ("exchange", "Exchange"), ("read", "Score"),
                     ("flat", "Equal"), ("prefix", f"First {CUTOFF}"), ("prior", "Prior")):
        cols = [cells(p["comparison"]["effects"][k]) for p in panels.values()]
        rows.append(label + " & " + " & ".join(cols) + r" \\")
    values["GUARD"] = "\n".join(rows)
    for name, p in panels.items():
        n = p["source"]["targets"]
        g = p["evidence"]["work"]["guard"]
        values[name.upper()] = (f'{g["stopped"]} of {n // 256} suffixes and made '
                                f'{g["reads"]:,} of {n:,} lookups')
    values["LOST"] = panels["packed"]["comparison"]["effects"]["safe"]["worse"]
    rows = []
    labels = dict(C4_16="Copy", RL="RL", RA="RA")
    for arm, title in (("base", "Base"), ("bag", "Counts")):
        for base, label in labels.items():
            e = effects[base, arm, "select"]
            left, right = (levels[base, k]["mean"] for k in (arm, "select"))
            rows.append(rf"{label}, {title} & {left:.6f} & {right:.6f} & {cells(e)} & {e['wins']} \\")
    for _, a, b in ORDER[-2:]:
        e = effects["difference", a, b]
        x, y = (effects[k, "base", "select"]["mean"] for k in (a, b))
        rows.append(rf"{labels[a]} \(-\) {labels[b]} & \({x:+.6f}\) & \({y:+.6f}\) & "
                    rf"{cells(e)} & {e['wins']} \\")
    reads = d[OVERLAP]["comparison"]["work"]["stops"]["RA"]["reads"]
    values.update(OVERLAP="\n".join(rows), SKIP=f"{100*(N-reads)/N:.2f}",
                  STOP=f'{levels["RA", "stop"]["mean"]:.6f}',
                  SAVED=f'{effects["RA", "select", "stop"]["mean"]:.6f}')
    text = TEMPLATE.read_text()
    for k, v in values.items():
        marker = "@" + k + "@"
        need(text.count(marker) == 1)
        text = text.replace(marker, str(v))
    need("@" not in text.replace("@{}", ""))
    return text


def verify():
    need(TEX.read_bytes() == render(load()).encode())


if __name__ == "__main__":
    print(render(load()), end="")
