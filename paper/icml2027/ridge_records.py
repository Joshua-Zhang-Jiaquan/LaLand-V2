"""Reconcile frozen ridge fits, association controls and paired CPU timing."""

from hashlib import sha256
import json
from math import fsum, isfinite

from cycle_four_records import BASE, ROOT, need

TEX = ROOT / "results/ridge.tex"
TEMPLATE = ROOT / "ridge_template.tex"
DESIGN = "prefix_ridge/DESIGN.md"
FIT = "prefix_ridge/registration.json"
VAL = "prefix_ridge/training-validation.json"
PRIOR = "prefix_ridge/result.json"
PLAN = "ridge_binding/DESIGN.md"
RESULT = "ridge_binding/result.json"
COST_PLAN = "ridge_cost/DESIGN.md"
COST = "ridge_cost/result.json"
SOURCES = {
    DESIGN: "7a027b34f11b6ee5d4a75243290225ae6eb44751636527bf878ba462e601d8eb",
    FIT: "b8fe63cc4bf350c7ddd1766a8c7f135c197598764423eb5f4a2249c4194f79f5",
    VAL: "83b773484314179db46b165d00a8aa75b8ddb7a3277bbcec45777bbb6e151f80",
    PRIOR: "8cc8c5dbab30b20f21274833d3396554fe55ac7063f0d73c47810ce7d3be7583",
    PLAN: "6904578bac12341fe9f4c6cea8bab40852d7742d1be1f774982d434b2320e62d",
    RESULT: "74703f3b9a2e495bcfd582c09049628370cef17b1a29387167c8d81859944b16",
    COST_PLAN: "49ebabd4b673faba4b46c3248eb448a21d68f5504e6a1fe8d134eecf766f3983",
    COST: "d7d0ce25414cd51b73436f33e877bf0785dacaa97784df972c3e5d225eb9fca5",
}
SHARED = set()
DOMAINS = ("English", "Chinese", "math", "QA")
SOLVERS = ("O", "D", "T", "C1", "C2", "C4", "C8")
OLDER = ("P", "L", "R")
ROWS = ("O", "D", "T", "C2", "C4", "E", *OLDER)
N = 64 * 256


def load():
    data = {}
    for key, pin in SOURCES.items():
        raw = (BASE / key).read_bytes()
        need(sha256(raw).hexdigest() == pin)
        data[key] = json.loads(raw) if key.endswith(".json") else raw.decode()
    return data


def encoded(obj, *, pretty=False):
    style = dict(indent=2) if pretty else dict(separators=(",", ":"))
    return json.dumps(obj, sort_keys=True, allow_nan=False, **style).encode()


def close(x, expected):
    need(type(x) in (int, float) and isfinite(x) and abs(x - expected) <= 2e-12)


def provenance(d):
    reg, val, old, new = (d[k] for k in (FIT, VAL, PRIOR, RESULT))
    header = reg["header"]
    source = header["prior"]
    need(reg["binding"] == sha256(encoded(header) + b"\n").hexdigest()
         and source["source"][DESIGN] == SOURCES[DESIGN])
    for phrase in ("Let d be 64", "0.25 I + d M / max(d,t)", "at most 79 candidates",
                   "vᵀb[i] / sqrt(c[i])", "vᵀb[i] / c[i]", "vᵀlast[i]"):
        need(phrase in d[DESIGN])
    for phrase in ("E's original 56 scoring coefficients", "absolute position 12,288",
                   "+4096", "−4096", "strictly more than 4,096", "joint upper limit"):
        need(phrase in d[PLAN])
    need(header["arms"] == list("DKTE") and set(reg["modes"]) == set("DKTE")
         and header["features"] == 56 and header["penalty"] == .0001 and header["threads"] == 1
         and source["training"] == 192 and source["validation"] == 48 and source["per_history"] == 256)
    common = reg["modes"]["E"]["inputs"]
    for path, m in reg["modes"].items():
        x = m["inputs"]
        need(path == m["arm"] and m["rank"] == 56 and m["status"] == 0
             and x["labels"] == 192 * 256 and x["targets"] == common["targets"]
             and x["candidates"] == source["support"] and x["in_list"] == common["in_list"]
             and x["base_nll"] == common["base_nll"] == m["initial"])
        close(m["objective"], m["train_nll"] + .5 * header["penalty"] * m["norm"] ** 2)
        for run in m["timings"].values():
            close(run["nats"], m["train_nll"])
    need(len({m["coefficients"] for m in reg["modes"].values()}) == 4)
    b, a, h = val["binding"], old["binding"], new["binding"]
    need(b["registration"] == a["registration"] == SOURCES[FIT] and b["interval"] == [192, 240]
         and b["order"] == source["token_digest"] and val["documents"] == 48
         and val["targets"] == b["labels"] == 48 * 256 and a["training_validation"] == SOURCES[VAL])
    need(h["prior"] == SOURCES[PRIOR] and h["records"] == old["records"] and h["base"] == a
         and a["model"] == "F2" and a["step"] == 11778 and a["seed"] == 42
         and a["positions"] == 10**10 and a["documents"] == 64 and a["targets"] == N)
    need(h["panel"] == new["panel_digest"] == old["panel_digest"] == old["panel"] != val["panel"]
         and h["targets"] == new["linked_targets"] == old["linked_targets"] != val["suffixes"])
    pins = h["sources"]
    need(all(pins[name] == SOURCES[name] for name in (FIT, VAL, PRIOR, PLAN)))
    for name in ("__init__", "panel", "reference", "report", "scoring"):
        key = f"prefix_ridge/{name}.py"
        need(pins[key] == source["source"][key])
    v = new["verification"]
    need(v["entries"] == old["work"]["entries"] and v["direct"] == 64 and v["edits"] == 70
         and max(v["worst"].values()) <= 1e-12 and v["maxima"]["direct_max_error"] <= 1e-10
         and v["maxima"]["compat_all"] == 0 and not any(v["clipped"].values()))


def family(s, audit, n):
    """Reconstruct each joint band. Resampling itself requires the histories."""
    need(s["documents"] == 64 and s["targets"] == N and s["draws"] == 20000
         and s["seed"] == 177313 and n == len(s["effects"]) == audit["effects"]
         and audit["constant"] == 0 and 0 <= audit["maximum"] < 1.e-12)
    close(s["critical"], audit["critical"])
    for e in s["effects"]:
        need(e["descriptive"] is False and e["sd"] > 0 and set(e["domains"]) == set(DOMAINS))
        close(e["mean"], fsum(e["domains"].values()) / 4)
        for sign, limit in zip((-1, 1), e["simultaneous"], strict=True):
            close(limit, e["mean"] + sign * s["critical"] * e["sd"])
        need(e["wins"] + e["ties"] + e["losses"] == 64)
        for key in ("wins", "ties", "losses"):
            need(e[key] == sum(e["by_domain"][d][key] for d in DOMAINS))


def levels(old, new):
    """Keep the first study's two-step-head crop distinct from the exact-head crop."""
    earlier = old["comparison"]
    need(earlier["protocol"] == "MAIN-PREFIX-RIDGE" and earlier["sha256"] ==
         sha256(encoded({k: v for k, v in earlier.items() if k != "sha256"})).hexdigest())
    family(earlier["loss"], old["independent"]["loss"], 12)
    prior = earlier["readers"]
    need(set(prior) == set("ODKTEAPX"))
    for r in prior.values():
        need(r["documents"] == 64 and r["targets"] == N and set(r["domains"]) == set(DOMAINS))
        close(r["nll"], fsum(r["domains"][d]["nll"] for d in DOMAINS) / 4)
    for e in earlier["loss"]["effects"]:
        close(e["mean"], prior[e["left"]]["nll"] - prior[e["right"]]["nll"])
    s = new["comparison"]
    family(s, new["independent"], 14)
    need([r["path"] for r in s["losses"]] == [*SOLVERS, "E", *OLDER])
    results = {r["path"]: r for r in s["losses"]}
    for path, r in results.items():
        need(set(r["domains"]) == set(r["by_domain"]) == set(DOMAINS)
             and r["correct"] == sum(r["by_domain"].values()) and 0 <= r["correct"] <= N)
        close(r["mean"], fsum(r["domains"].values()) / 4)
        if path in ("O", "D", "T", "E"):
            close(r["mean"], prior[path]["nll"])
            for dom in DOMAINS:
                close(r["domains"][dom], prior[path]["domains"][dom]["nll"])
                need(r["by_domain"][dom] == prior[path]["domains"][dom]["hits"])
    return results


def contrasts(s, readers):
    pairs = [(k, "E") for k in SOLVERS] + [("C2", "C4")] + [(k, "E") for k in OLDER]
    rows = s["effects"]
    for (a, b), e in zip(pairs, rows[:11], strict=True):
        need((e["left"], e["right"]) == (a, b))
        left, right = readers[a], readers[b]
        close(e["mean"], left["mean"] - right["mean"])
        need(e["fixed"] - e["broken"] == right["correct"] - left["correct"])
        for dom in DOMAINS:
            close(e["domains"][dom], left["domains"][dom] - right["domains"][dom])
        need(sum(g["targets"] for g in e["groups"].values()) == N)
        close(e["mean"], fsum(g["contribution"] for g in e["groups"].values()))

    checks = {}
    for k, direct, far in zip(OLDER, rows[8:11], rows[11:], strict=True):
        g = direct["groups"]["far"]
        need((far["left"], far["right"], far["group"]) == (k, "E", "far")
             and far["denominator"] == N and far["targets"] == g["targets"] == rows[11]["targets"])
        close(far["mean"], g["contribution"])
        close(far["mean"], g["gain"] * g["targets"] / N)
        checks[k] = direct["mean"] >= .010 and direct["simultaneous"][0] > 0
        checks[k + "_far"] = far["simultaneous"][0] > 0
    checks["older_binding"] = all(checks.values())
    step, gap = rows[7], rows[5]
    checks["C4_improves"] = step["mean"] >= .002 and step["simultaneous"][0] > 0
    checks["C4_retains"] = gap["simultaneous"][1] < .002
    checks["four_step"] = checks["C4_improves"] and checks["C4_retains"]
    need(s["checks"] == checks and checks["four_step"] and not checks["older_binding"])
    need(step["mean"] > .002 and gap["simultaneous"][0] > 0
         and all(e["mean"] < .010 for e in rows[8:11])
         and rows[8]["simultaneous"][0] < 0 < rows[8]["simultaneous"][1]
         and rows[11]["simultaneous"][0] > 0
         and all(e["simultaneous"][0] > 0 for e in rows[9:11])
         and all(e["simultaneous"][0] < 0 < e["simultaneous"][1] for e in rows[12:14]))


def timing(d):
    """Check the fixed-input join and CPU decision. Ratios need paired histories."""
    quality, cost = d[RESULT], d[COST]
    b, s = cost["binding"], cost["clocks"]
    need(b["previous"] == quality["binding"] and b["history"] == quality["records"]
         and all(b["sources"][k] == SOURCES[k] for k in (RESULT, COST_PLAN))
         and cost["panel_digest"] == quality["panel_digest"]
         and cost["linked_targets"] == quality["linked_targets"]
         and cost["entries"] == quality["verification"]["entries"])
    need(b["units"] == "ns" and b["threads"] == 1 and b["repeats"] == s["repetitions"] == 6
         and b["paths"] == ["C2", "C4", "E"] and b["cuts"] == ["trace", "score"]
         and b["group"] == s["documents"] == quality["comparison"]["documents"] == 64
         and s["draws"] == 20000 and s["seed"] == 177313 and s["primary"] == "cpu/score/C4/E")
    need(cost["verification"] == dict(absolute=0., intervals=12, verified=96))
    plan = " ".join(d[COST_PLAN].split())
    for phrase in ("frozen O and E scoring weights", "all six permutations", "median time of six",
                   "prompt ingestion", "batched suffix readout", "exclude F2 execution, key projection",
                   "upstream sparse search and O baseline", "data and label I/O",
                   "releasing the returned arrays", "CPU through score", "48 of 64 histories"):
        need(phrase in plan)
    need(set(s["clocks"]) == {"cpu", "wall"})
    for cuts in s["clocks"].values():
        need(set(cuts) == set(b["cuts"]))
        for cut in b["cuts"]:
            cell = cuts[cut]
            need(set(cell["paths"]) == set(b["paths"])
                 and set(cell["ratios"]) == {"C2/E", "C4/E", "C4/C2"})
            for arm, t in cell["paths"].items():
                need(0 < t["median_ns"] <= t["p95_ns"] and len(t["position_ns"]) == 3)
                if cut == "score":
                    prev = cuts["trace"]["paths"][arm]
                    need(all(t[k] > prev[k] for k in ("median_ns", "p95_ns"))
                         and all(a > z for a, z in zip(t["position_ns"], prev["position_ns"])))
            for pair, r in cell["ratios"].items():
                lo, hi = r["ci95"]
                need(0 < lo <= r["median"] <= hi and type(r["faster"]) is int)
                # All 64 histories have the same ordering for these summaries.
                need((r["faster"] == 64 and hi < 1) if pair == "C2/E"
                     else (r["faster"] == 0 and lo > 1))
    primary = s["clocks"]["cpu"]["score"]["ratios"]["C4/E"]
    checks = dict(median=primary["median"] <= .90, upper=primary["ci95"][1] < 1.,
                  faster=primary["faster"] >= 48)
    need(s["checks"] == {**checks, "pass": all(checks.values())} and not any(checks.values()))


def validate(d):
    need(set(d) == set(SOURCES))
    provenance(d)
    readers = levels(d[PRIOR], d[RESULT])
    contrasts(d[RESULT]["comparison"], readers)
    timing(d)
    for key, pin in SOURCES.items():
        raw = d[key].encode() if key.endswith(".md") else encoded(d[key], pretty=True) + b"\n"
        need(sha256(raw).hexdigest() == pin)
    return readers


def interval(effect):
    lo, hi = effect["simultaneous"]
    return rf"\([{lo:.6f},{hi:.6f}]\)"


def render(d):
    readers = validate(d)
    effects = d[RESULT]["comparison"]["effects"]
    gaps = {e["left"]: e for e in effects[:11] if e["right"] == "E"}
    rows = []
    for name in ROWS:
        row = f"{name} & {readers[name]['mean']:.6f} & "
        if name == "E":
            row += "--- & ---"
        else:
            e = gaps[name]
            row += f"{e['mean']:.6f} & {interval(e)}"
        rows.append(row + r" \\")
    step = effects[7]
    contextual = d[PRIOR]["comparison"]["readers"]["X"]["nll"]
    costs = d[COST]["clocks"]
    score = costs["clocks"]["cpu"]["score"]
    pair = score["ratios"]["C4/E"]
    lo, hi = pair["ci95"]
    replacements = {
        "ROWS": "\n".join(rows), "WINS": str(step["wins"]), "GAIN": f"{step['mean']:.6f}",
        "INTERVAL": interval(step), "UPPER": f"{gaps['C4']['simultaneous'][1]:.6f}",
        "CONTEXT": f"{readers['E']['mean'] - contextual:.6f}",
        "FAR": f"{effects[11]['targets']:,}", "TARGETS": f"{effects[11]['denominator']:,}",
        "FAR_GAIN": f"{effects[11]['mean']:.6f}", "FAR_INTERVAL": interval(effects[11]),
        "C4_MS": f"{score['paths']['C4']['median_ns'] / 1e6:.3f}",
        "E_MS": f"{score['paths']['E']['median_ns'] / 1e6:.3f}",
        "C4_RATIO": f"{pair['median']:.6f}", "CPU_BAND": rf"\([{lo:.6f},{hi:.6f}]\)",
        "CPU_WINS": f"{pair['faster']}/{costs['documents']}",
        "C2_RATIO": f"{score['ratios']['C2/E']['median']:.6f}",
    }
    text = TEMPLATE.read_text()
    for key, value in replacements.items():
        marker = "@" + key + "@"
        need(text.count(marker) == 1)
        text = text.replace(marker, value)
    return text


def verify():
    need(TEX.read_bytes() == render(load()).encode())


if __name__ == "__main__":
    print(render(load()), end="")
