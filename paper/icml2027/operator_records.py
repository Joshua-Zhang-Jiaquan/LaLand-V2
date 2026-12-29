"""Rebuild the CPU appendix from seven byte-pinned, case-free measurements."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import median

ROOT = Path(__file__).resolve().parent
INPUTS = ROOT.parents[1] / "experiments/icml2027"
TEX = ROOT / "results/operator_detail.tex"
SOURCES = {
    "mass_replay/evidence/stress.json": "29b75d271bc07a5751aef678f0be06101069a8380e1834484ea08a57aec7a13e",
    "mass_replay/evidence/timing-a.json": "4c5cff36fe2317cbc30a628d6fd2101ae6cba81357bfabad8df24cf259192fb4",
    "mass_replay/evidence/timing-b.json": "513341c2cc90d6fc6c2eecd6429f4c422d3fb32bb5e4cea4a10db6a60604f449",
    "resident_cache/evidence.json": "d711f974f9297c2759b4e8b3ed2b28c0c59259b51635a78876b3af40c7b2edcf",
    "page_staging/evidence.json": "d4e8a4eced7efd0c9b4b40c9f77b7bda5b45a68016b6114d36b802bbe6104adb",
    "packed_prefill/operations.json": "1c6346193bf6a75aa950d2600c9f78a42676795ab9785185fc1020f04e377637",
    "packed_prefill/singletons.json": "469c25766f33882fd727be72bcedace89f1fb3fa3bcb57cdae3266efcd3cd523",
}
MODES = {"native": "Subtraction", "batch": "Always positive", "adaptive": "Selective"}


def need(ok, why):
    if not ok:
        raise ValueError(why)


def read(root=INPUTS):
    data = {}
    for k, v in SOURCES.items():
        blob = (root / k).read_bytes()
        need(sha256(blob).hexdigest() == v, "changed measurement " + k)
        data[k] = json.loads(blob)
    return data


def number(x):
    need(math.isfinite(x) and x >= 0, "invalid error")
    if x >= 1:
        return f"{x:.3g}"
    mantissa, exponent = f"{x:.2e}".split("e")
    return rf"\({mantissa}\times 10^{{{int(exponent)}}}\)"


def numerical(p):
    c = p["counterexample"]
    need(
        p["threshold"] == 1 / 16
        and c["alarm"] is False
        and c["mass"] == c["exact"] == c["batch"]
        and c["adaptive"] == 0,
        "counterexample",
    )
    cells = p["cases"]
    need(len(cells) == 12, "stress cells")
    for d in cells:
        flags = d["alarms"]
        need(
            len(flags) == len(d["seeds"])
            and len(set(flags)) == 1
            and all(type(x) is bool for x in flags)
            and d["adaptive"] == d["batch" if flags[0] else "native"],
            "repair decision",
        )
    values = dict(
        MASS=int(c["mass"]),
        EXACT=c["exact"],
        ZERO=int(c["adaptive"]),
        DEN=int(1 / p["threshold"]),
        ALARMS=sum(sum(d["alarms"]) for d in cells),
        CASES=sum(len(d["seeds"]) for d in cells),
    )
    rows = []
    for key, label in MODES.items():
        nonpositive = sum(d[key]["nonpositive_queries"] for d in cells)
        errors = [
            number(max(d[key][k] for d in cells))
            for k in ("mass_max_rel", "state_l2", "kv_grad_l2", "mixed_max_abs")
        ]
        rows.append(" & ".join([label, f"{nonpositive:,}", *errors]) + r" \\")
    need(values["CASES"] == 47 and values["ALARMS"] == 23, "panel size")
    return dict(values, ERROR_ROWS="\n".join(rows))


def timing(p):
    need(
        p["clock"] == "CPU process time" and p["threads"] == 1 and len(p["cases"]) == 32,
        "CPU clock",
    )
    categories = {"S": ("uniform", "recent", "repeated"), "F": ("frequent",), "D": ("delayed",)}
    vals = {}
    ids = set()
    for code, kinds in categories.items():
        subset = [z for z in p["cases"] if z["route"] in kinds]
        need(len(subset) == (24 if code == "S" else 4), "schedules")
        ratios = {"P": [], "N": []}
        for z in subset:
            ids.add((z["cut"], z["route"], z["pages"], z["gated"]))
            need(z["pages"] in (64, 256) and z["cut"] in (8, 64), "geometry")
            med = {}
            for treatment in MODES:
                triples = z["checks"][treatment]["ms"]
                need(
                    len(triples) == 6
                    and all(
                        len(t) == 3
                        and all(math.isfinite(x) and x > 0 for x in t)
                        and abs(t[0] + t[1] - t[2]) < 1e-4
                        for t in triples
                    ),
                    "clock readings",
                )
                med[treatment] = median(t[2] for t in triples)
            ratios["P"].append(med["adaptive"] / med["batch"])
            ratios["N"].append(med["adaptive"] / med["native"])
        if code == "S":
            vals.update(
                ROUTES=len(subset),
                REPAIRS=sum(z["work"]["repairs"] for z in subset),
                CALLS=f'{sum(z["work"]["calls"] for z in subset):,}',
            )
        for k, v in ratios.items():
            vals[code + k] = f"{median(v):.3f}"
    need(len(ids) == 32, "duplicate schedule")
    return vals


def find(p, **criteria):
    rows = [r for r in p["rows"] if all(r[k] == v for k, v in criteria.items())]
    need(len(rows) == 1, "missing or repeated workload")
    return rows[0]


def caches(res, stage):
    need(
        stage["reference"] == SOURCES["resident_cache/evidence.json"]
        and len(res["rows"]) == 18
        and len(stage["rows"]) == 24,
        "cache comparison",
    )
    geom = dict(batch=1, span=16384)
    values = []
    for f in ("dense", "sparse", "hybrid"):
        full = find(res, family=f, served=False, **geom)
        request = find(res, family=f, served=True, **geom)
        need(full["native_peak"] == 3670016 and full["resident_peak"] == 2**21, "full peak")
        if f == "dense":
            need(request["resident_peak"] == full["resident_peak"], "dense storage")
            dense = request["native_peak"]
            continue
        old = find(stage, family=f, served=True, external=2, **geom)
        need(
            request["trajectory"] == old["trajectory"]
            and request["resident_peak"] == old["history_peak"],
            "history",
        )
        a, b = old["decode_old_bytes_without_reuse"], old["decode_old_bytes"]
        need(
            a == 32 * b and old["meter"]["old_bytes"] == b + old["prompt_old_bytes"],
            "read decomposition",
        )
        values.append(
            dict(
                SAVE=f'{request["native_peak"]-request["resident_peak"]:,}',
                AFTER=b // 1024,
                BEFORE=f"{a//1024:,}",
                PROMPT=f'{old["prompt_old_bytes"]//1024:,}',
            )
        )
    need(values[0] == values[1], "sparse controls disagree")
    return dict(
        values[0],
        FULL=full["native_peak"] / 2**20,
        BASE=full["resident_peak"] // 2**20,
        DENSE=f"{dense/2**20:.3f}",
    )


def shared(p, s):
    need(
        s["reference"] == SOURCES["packed_prefill/operations.json"] and len(s["rows"]) == 20,
        "prefill grid",
    )
    for a, b in zip(p["rows"], s["rows"], strict=True):
        need(
            all(a[k] == b[k] for k in ("span", "batch", "state", "bf16"))
            and b["copy_savings"] == a["observed"]["net_copy_bytes_saved"]
            and b["native_storage"] >= b["compact_storage"],
            "storage control",
        )
    small = find(s, batch=1, span=4096, bf16=True)
    big = find(s, batch=1, span=16384, bf16=True)
    need(
        big["copy_savings"] == big["compact_savings"] == big["native_savings"]
        and small["copy_savings"] < 0 < small["compact_savings"] < small["native_savings"],
        "singleton tradeoff",
    )
    return dict(
        N=len(s["rows"]),
        PENALTY=-small["copy_savings"] // 1024,
        SMALL=small["compact_savings"] // 1024,
        LARGE=small["native_savings"] // 1024,
        EXTRA=(small["native_storage"] - small["compact_storage"]) // 1024,
        TOTAL=big["copy_savings"] / 2**20,
    )


def build(data):
    need(set(data) == set(SOURCES), "input roster")
    need(
        all(
            d["device"] == "cpu"
            and (
                d.get("hardware_qualified") is False
                if k.startswith("mass_")
                else d.get("approved") is False and d.get("synthetic") is True
            )
            for k, d in data.items()
        ),
        "scope",
    )
    stress, run1, run2, res, stage, p, s = (data[k] for k in SOURCES)
    values = numerical(stress)
    a, b = timing(run1), timing(run2)
    for k in ("ROUTES", "REPAIRS", "CALLS"):
        need(a[k] == b[k], "unmatched work")
        values[k] = a[k]
    for k in ("SP", "SN", "FP", "FN"):
        values[k] = f"{a[k]} and {b[k]}"
    values.update(caches(res, stage))
    values.update(shared(p, s))
    template = (ROOT / "operator_template.tex").read_text()
    need(set(re.findall("@([A-Z_]+)@", template)) == set(values), "substitution roster")
    for k, v in values.items():
        template = template.replace("@" + k + "@", str(v))
    need("@" not in template, "incomplete rendering")
    return template


def verify():
    text = build(read())
    need(text == TEX.read_text(), "CPU appendix drift")
    return text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--render", action="store_true")
    if parser.parse_args().render:
        TEX.write_text(build(read()))
    verify()
    print("Verified seven CPU measurements and three numerical rows")
