"""Rebuild the opening-vote and passage tables from paired development aggregates."""

from hashlib import sha256
import json
from math import fsum, log

import calibration_records as calibration
from cycle_four_records import BASE, ROOT, need

TEX = ROOT / "results/passage.tex"
TEMPLATE = ROOT / "passage_template.tex"
VOTE, REGION, READ = "vote_state", "region_trust", "passage_read"
VALUE, ABSTAIN = "remote_value/result.json", "remote_abstain/result.json"
CACHE, PACKED = calibration.CACHE, calibration.PACKED
SHARED = {CACHE, PACKED}
SOURCES = {
    VALUE: "d7900eaf359cb9852b17acb4992ae0035baeda93d4a74827def2a72a30137704",
    ABSTAIN: "74c1f6ad71401c699e52aa0b1a8eb93d0a57fc448d3737dd84c286f59ba1d840",
    "vote_state/DESIGN.md": "b02024603f020a58ae6cae586cef364ed413574b9bc86faf1194df7488efcb32",
    "vote_state/ordinary.json": "7a206aaa626f2cdd9c4cb1029419e19ef1efb86a788faf7c7c6a508223c29633",
    "vote_state/packed.json": "3c6b1b9d030cc0e1c3e0161619d75f12c7a41a9cdad5934b0a3189fbcbea4e60",
    "region_trust/DESIGN.md": "fd430a2c51442e8c43aa71e1a3a24badbdf072df61711faec101a9b2a4e664bb",
    "region_trust/ordinary.json": "395b18edd6c291bb2297b0ae602cc68f3a6953a9e5c2a1f6e772d75fe896fbc1",
    "region_trust/packed.json": "5bddc798e5a4dae9a0a21c361a06380fcf057fbd37596e7d434fc09ae13db662",
    "passage_read/DESIGN.md": "92f96a8406c1aac5ae93f41046f770a9eb7046a0692efb7e1293579a4a93922d",
    "passage_read/ordinary.json": "af2a4064b435243f88d0c08d49a13ca563ee469c5d093d3593e15ec4af3d2fe3",
    "passage_read/packed.json": "c117713a96db336e942e5177a52b621cfb4836f1afe76ca3feadd65ee378b96e",
}
PANELS = {"ordinary": (16384, 12288, 30, ("english", "chinese", "math", "qa")),
          "packed": (524288, 258048, 10, ("english", "chinese"))}
VERSIONS = {VOTE: "vote-trust-v1", REGION: "region-trust-v1", READ: "passage-read-v1"}
DIFFS = {
    VOTE: {k: "safe" for k in "keep return half pooled split switch recent exchange_safe native".split()}
          | {"exchange_keep": "exchange_safe"},
    REGION: {k: "region" for k in "pooled stripe safe half return keep recent exchange_region native".split()}
            | {"exchange_pooled": "exchange_region"},
    READ: {k: "read" for k in "safe rotate donor recent exchange native flat".split()},
}


def pins():
    return SOURCES | {k: calibration.SOURCES[k] for k in SHARED}


def load():
    d = {}
    for key, pin in pins().items():
        raw = (BASE / key).read_bytes()
        need(sha256(raw).hexdigest() == pin)
        d[key] = json.loads(raw) if key.endswith(".json") else raw.decode()
    return d


def close(a, b):
    need(abs(a - b) < 2.e-12)


def provenance(d, panel):
    """Check widths, the unit of inference and the two independent links to Safe."""
    width, opening, n, domains = PANELS[panel]
    pairs = n * len(domains)
    vote, region, read = (d[f"{k}/{panel}.json"] for k in VERSIONS)
    for study, h in ((VOTE, vote), (REGION, region["source"]), (READ, read["source"])):
        need(h["panel"] == panel and h["version"] == VERSIONS[study]
             and h["design"] == SOURCES[f"{study}/DESIGN.md"]
             and h["domains"] == list(domains) and h["pairs"] == pairs and h["targets"] == 512 * pairs
             and h["width"] == width and h["opening"] == opening
             and h["minimum_lag"] == width - 255 - opening
             and h["model"] == "F2" and h["step"] == 11778 and h["seed"] == 42
             and h["draws"] == 10000 and h["numpy"] == "1.26.4")
    need(region["source"]["parent"] == read["source"]["parent"] == SOURCES[f"{VOTE}/{panel}.json"]
         and region["source"]["groups"] * 4096 == opening == read["source"]["blocks"] * 256
         and read["source"]["key_size"] == 128 and read["source"]["gap"] == 16)

    parents = [CACHE] if panel == "ordinary" else [PACKED, VALUE, ABSTAIN]
    need(vote["parents"] == {k.split("/")[0]: pins()[k] for k in parents})
    for key in parents:
        record = d[key]
        need(record["arm"] == "F2" and record["step"] == 11778 and record["positions"] == 10**10
             and record["pairs"] == pairs and record["targets"] == vote["targets"]
             and record["seed"] == 42 and record["draws"] == 10000)
    if panel == "ordinary":
        old = d[CACHE]["levels"]
        original = dict(keep=old["calibrated16"], recent=old["calibrated4"],
                        native=old["native4"], exchange_keep=old["calibrated_exchange"])
    else:
        old = d[PACKED]["levels"]
        need(d[PACKED]["population"] == "constructed" and vote["minimum_lag"] > 262144)
        for k, prev in ((VALUE, PACKED), (ABSTAIN, VALUE)):
            need(d[k]["parent"] == pins()[prev] and d[k]["levels"]["intact"] == old["intact"]
                 and d[k]["minimum_lag"] == vote["minimum_lag"] and d[k]["opening"] == opening)
        original = {"keep": old["intact"], "exchange_keep": old["exchange"], "native": old["native"],
                    "recent": old["recent"], "return": d[ABSTAIN]["levels"]["both_abstain"]}
    for key, earlier in original.items():
        level = vote["levels"][key]
        close(level["mean"], earlier["mean"])
        for domain in domains:
            close(level["by_domain"][domain], earlier["by_domain"][domain])
    for later, common in ((region, "pooled keep return half safe recent native exchange_pooled"),
                          (read, "safe recent native")):
        need(all(later["comparison"]["levels"][k] == vote["levels"][k] for k in common.split()))
    return vote, region, read


def family(panel, study, comparison):
    """Derive every mean and joint interval. Individual pair scores are unavailable."""
    _, _, n, domains = PANELS[panel]
    pairs = len(domains) * n
    levels, effects = comparison["levels"], comparison["effects"]
    critical = comparison["critical"]
    need(critical > 0 and 0 <= comparison["resample_error"] < 1.e-12
         and effects.keys() == DIFFS[study].keys())
    for level in levels.values():
        need(set(level["by_domain"]) == set(domains) and min(level["by_domain"].values()) >= 0)
        close(level["mean"], fsum(level["by_domain"].values()) / len(domains))
    for left, right in DIFFS[study].items():
        a, b, e = levels[left], levels[right], effects[left]
        mu = e["mean"]
        close(a["mean"] - b["mean"], mu)
        need(set(e["by_domain"]) == set(domains))
        for domain in domains:
            close(a["by_domain"][domain] - b["by_domain"][domain], e["by_domain"][domain])
        close(mu, fsum(e["by_domain"].values()) / len(domains))
        radius = critical * e["scale"]
        need(e["scale"] > 1.e-15 and e["band"] == [mu - radius, mu + radius])
        good, bad, ties, removed = (e[k] for k in ("better", "worse", "ties", "removed"))
        need(all(type(k) is int and k >= 0 for k in (good, bad, ties, removed))
             and good + bad + ties == pairs and removed == min(good, 3))
        for sign, count in ((1, good), (-1, bad)):
            need(count >= sum(sign * x > 1.e-12 for x in e["by_domain"].values()))
        trimmed = e["trimmed"]
        removed_sum = pairs * mu - (pairs - removed) * trimmed
        need(trimmed <= mu + 1.e-12 and (good > removed or trimmed <= 1.e-12)
             and (bad or trimmed >= -1.e-12) and (removed or abs(trimmed - mu) < 1.e-12)
             and removed * max(0., *e["by_domain"].values()) - 1.e-12 <= removed_sum
             <= pairs * a["mean"] + 1.e-12)
    return effects


def decisions(study, e):
    """Use unrounded gains. Trimming is descriptive only in the initial vote study."""
    def positive(k):
        return e[k]["scale"] > 0 and e[k]["band"][0] > 0

    def robust(k):
        return positive(k) and e[k]["trimmed"] > 0

    if study == VOTE:
        return dict(trust=all(map(positive, ("keep", "return", "half", "pooled")))
                    and e["keep"]["mean"] >= .002,
                    history=positive("recent") and positive("exchange_safe"))
    if study == REGION:
        return dict(location=positive("pooled") and positive("stripe") and e["pooled"]["mean"] >= .002,
                    distance=robust("recent") and robust("exchange_region"))
    need(study == READ)
    association = all(map(robust, ("safe", "rotate", "donor"))) and e["safe"]["mean"] >= .002
    distance = robust("recent") and robust("exchange")
    return dict(association=association, distance=distance, weighting=robust("flat"),
                advance=association and distance)


def evidence(d, panel, vote, region, read):
    total = vote["targets"]
    for view in ("intact", "exchange"):
        proof = region["evidence"][view]
        gates = vote["views"][view]["gates"].values()
        need(max(proof["maximum"].values()) <= 2.e-10)
        for mode in ("pool", "stripe", "region"):
            work = proof["work"][mode]
            need(work["positions"] == sum(g["eligible"] for g in gates)
                 and work["votes"] == sum(g["votes"] for g in gates))
    evidence = read["evidence"]
    work, parts = evidence["work"], evidence["parts"]
    need(work["retrieved"] == work["changed"] == total and work["blocks"] == total * 4
         and work["index_bytes"] == 248070 * 10 + 512 * read["source"]["blocks"]
         and 0 < work["mean_rate"] <= work["peak_rate"] <= .125
         and max(evidence["maximum"].values()) <= 1.e-9)
    for k in ("read", "rotate", "donor", "exchange", "flat"):
        base = vote["levels"]["exchange_safe" if k == "exchange" else "safe"]
        for name, value in read["comparison"]["levels"][k]["by_domain"].items():
            need(value - base["by_domain"][name] <= log(4.) / 256 + 1.e-9)
    if panel == "ordinary":
        supported = d[CACHE]["views"]["intact"]["cost"]["supported"]
    else:
        counts = d[PACKED]["views"]["intact"]["counts"]
        supported = counts["exact_supported"] + counts["short_supported"]
    need(parts["present"]["count"] == supported and parts["absent"]["count"] == total - supported
         and all(0 <= p["supported"] <= p["count"] for p in parts.values()))
    close(fsum(p["contribution"] for p in parts.values()), read["comparison"]["effects"]["safe"]["mean"])


def validate(d):
    need(d.keys() == pins().keys())
    panels = {}
    for panel in PANELS:
        vote, region, read = provenance(d, panel)
        evidence(d, panel, vote, region, read)
        comparisons = {VOTE: vote, REGION: region["comparison"], READ: read["comparison"]}
        ordinary = panel == "ordinary"
        expected = {VOTE: dict(history=ordinary, trust=ordinary),
                    REGION: dict(distance=ordinary, location=False),
                    READ: dict(advance=ordinary, distance=ordinary, association=ordinary, weighting=False)}
        for study, comparison in comparisons.items():
            effects = family(panel, study, comparison)
            result = decisions(study, effects)
            need(result == expected[study] and comparison["decisions"].keys() == result.keys()
                 and all(comparison["decisions"][k] is value for k, value in result.items()))
        r, p = region["comparison"]["effects"], read["comparison"]["effects"]
        need(vote["effects"]["keep"]["band"][0] > 0 and r["pooled"]["mean"] < .002
             and p["flat"]["band"][0] < 0 < p["flat"]["mean"] < p["flat"]["band"][1])
        if ordinary:
            need(r["safe"]["band"][1] < 0 and r["pooled"]["band"][0] > 0
                 and r["stripe"]["band"][0] > 0)
        else:
            need(p["safe"]["worse"] == vote["pairs"] and p["safe"]["band"][1] < 0)
            for e in (r["recent"], r["exchange_region"], p["recent"], p["exchange"]):
                need(e["mean"] > 0 > e["trimmed"] and e["band"][0] < 0 < e["band"][1])
        panels[panel] = comparisons
    # Pin the pair counts and trimmed means that cannot be rederived from pooled levels.
    for key, pin in pins().items():
        obj = d[key]
        raw = obj if type(obj) is str else json.dumps(obj, sort_keys=True, allow_nan=False, indent=2) + "\n"
        need(sha256(raw.encode()).hexdigest() == pin)
    return panels


def render(d):
    panels = validate(d)
    ordinary, packed = panels["ordinary"], panels["packed"]

    def cells(e, places):
        low, high = e["band"]
        return (rf"\({e['mean']:+.{places}f}\) & "
                rf"\([{low:+.{places}f},{high:+.{places}f}]\)")

    votes = []
    for study, key, left, right in ((VOTE, "keep", "Keep", "Safe"),
                                    (VOTE, "pooled", "Pool", "Safe"),
                                    (REGION, "pooled", "Pool", "Region"),
                                    (REGION, "stripe", "Stripe", "Region")):
        columns = [cells(p[study]["effects"][key], 6) for p in panels.values()]
        votes.append(rf"{left} \(-\) {right} & " + " & ".join(columns) + r" \\")

    rows = []
    for name, group in panels.items():
        label = "16K" if name == "ordinary" else "524K"
        n = group[VOTE]["pairs"]
        for k, control in (("safe", "Safe"), ("rotate", "Rotate"), ("donor", "Donor"),
                           ("recent", "Crop"), ("exchange", "Exchange"), ("flat", "Equal")):
            e = group[READ]["effects"][k]
            rows.append(rf"{label} & {control} & {cells(e, 7)} & "
                        rf"\({e['trimmed']:+.7f}\) & {e['better']}/{n} \\")

    def losses(group):
        return " to ".join(f'{group[READ]["levels"][k]["mean"]:.6f}' for k in ("safe", "read"))

    parts = d[f"{READ}/ordinary.json"]["evidence"]["parts"]
    values = dict(VOTES="\n".join(votes), ROWS="\n".join(rows),
                  ORDINARY=losses(ordinary), PACKED=losses(packed),
                  LAG=f'{packed[VOTE]["minimum_lag"]:,}', WORSE=packed[READ]["effects"]["safe"]["worse"],
                  GAP=f'{-ordinary[REGION]["effects"]["safe"]["mean"]:.6f}',
                  ABSENT=f'{parts["absent"]["contribution"]:+.6f}',
                  PRESENT=f'{parts["present"]["contribution"]:+.6f}')
    text = TEMPLATE.read_text()
    for name, value in values.items():
        marker = "@" + name + "@"
        need(text.count(marker) == 1)
        text = text.replace(marker, str(value))
    need("@" not in text.replace("@{}", ""))
    return text


def verify():
    need(TEX.read_bytes() == render(load()).encode())


if __name__ == "__main__":
    print(render(load()), end="")
