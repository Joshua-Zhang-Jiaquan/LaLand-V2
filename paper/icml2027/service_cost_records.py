"""Bind the serial reader appendix to four public aggregates without request traces."""

from hashlib import sha256
import json
import math

from cycle_four_records import BASE, ROOT, need

TEX = ROOT / "results/service_cost.tex"
TEMPLATE = ROOT / "service_cost_template.tex"
GR = "sketch_service/summary.json"
PAIR = "sketch_service_pair/summary.json"
R0 = "stream_keys/serial-summary.json"
SCORE = "stream_keys/result.json"
SOURCES = {
    GR: "688fb403225b3524c840a8790c9eaa6df479ca1b4c286a56cec00264c28b36bd",
    PAIR: "17908ab27574dcf5906f1f766d054ec187a6167216c08a9863ecd02463d29214",
    R0: "18d404f4466b184d3cc4b4e62bb9fc3509b62970e4239330074cf7773c352793",
    SCORE: "0db4c9e89029e7cf65f4a393824caee5c5f4b202d5e6d9963e6b5330b9df355c",
}
SHARED = set()
CONTROLS = ("N4", "C16")
CUTS = ("eight", "closed")
ARMS = ("original", "optimized")
INDEX = dict(N4=0, C16=262144, GL=6244416, GR=7333976, R0=7295576)


def load():
    data = {}
    for name, pin in SOURCES.items():
        raw = (BASE / name).read_bytes()
        need(sha256(raw).hexdigest() == pin)
        data[name] = json.loads(raw)
    return data


def digest(obj, pretty=False):
    style = dict(indent=2) if pretty else dict(separators=(",", ":"))
    return sha256((json.dumps(obj, sort_keys=True, allow_nan=False, **style) + "\n").encode()).hexdigest()


def close(x, y):
    need(type(x) in (float, int) and math.isfinite(x) and abs(x - y) <= 2e-12)


def provenance(d):
    reg = d[SCORE]["registration"]
    need(reg["arm"] == "F2" and reg["step"] == 11778 and reg["positions"] == 10**10
         and reg["seed"] == 42 and reg["threads"] == 1)
    need(d[SCORE]["panel_digest"] == reg["panel"]
         == "f437ea474c7c73c4ac3ee4ff7ea3d2e1ca56430ec136b69ebcb469181ee38501"
         and d[SCORE]["linked_targets"] == reg["suffixes"]
         == "b3f2dfcceaaa136553b8755f9e5b7d0d74e98ad469f3908dede69779f44db772")
    first, pair, last = (d[name]["header"] for name in (GR, PAIR, R0))
    need(last["parent"] == pair["parent"] == SOURCES[GR] and last["pair"] == SOURCES[PAIR]
         and last["offline"] == SOURCES[SCORE] and last["design"] == reg["files"]["stream_keys/SERVICE.md"]
         and last["order"] == first["order"] != pair["order"])
    for name in (GR, PAIR, R0):
        obj = d[name]
        h = obj["header"]
        runtime = h["runtime"]
        need(digest(h) == obj["basis"] and h["fit"] == reg["fit"] and h["stream"] == reg["proof"]
             and h["joint"] == reg["prior"] == reg["files"]["sketch_local/result.json"]
             and all(h[k] == first[k] for k in ("cost", "params", "primary", "source")))
        need(runtime["threads"] == 1 and runtime["dtype"] == "cpu-bf16-autocast-no-cache"
             and runtime["model"] == "1b8ba7e38e901de706ecb6e195def900448269bbdb3c4d4db685cbd8920559a5"
             and all(runtime[k] == first["runtime"][k] for k in ("history", "sidecar", "compiler"))
             and obj["replica"] == d[GR]["replica"])
        need(all(0 <= x <= 1.e-12 for x in obj["max_error"].values()))
        need(obj["summary"]["seed"] == 42 and obj["summary"]["draws"] == 10000)


def trial(s, reader):
    """Verify the four paired comparisons within one trial, using process CPU."""
    need(s["unit"] == "ns" and s["documents"] == 16 and s["requests"] == 4 * 16
         and s["targets_per_path"] == 16 * 33 and set(s["paths"]) == {*CONTROLS, "GL", reader})
    paths = s["paths"]
    for key, p in paths.items():
        need(p["index_bytes"] == INDEX[key] and 0 <= p["hits"] <= 528 and p["mean_nll"] >= 0.)
        close(p["accuracy"], p["hits"] / 528)
        for clock in ("cpu", "wall"):
            prev = 0
            for cut in ("prefill", "first", "eight", "32", "33", "closed"):
                v = p[clock][cut]
                need(prev < v["median"] <= v["p95"])
                prev = v["median"]
        if key != reader:
            estimates = s["quality"][key]
            close(estimates["nll"]["mean"], p["mean_nll"] - paths[reader]["mean_nll"])
            close(estimates["accuracy"]["mean"], p["accuracy"] - paths[reader]["accuracy"])
    for control in CONTROLS:
        key = reader + "/" + control
        for cut in CUTS:
            row = s["ratios"]["cpu"][key][cut]
            lo, hi = row["ci9875"]
            need(0 < lo <= row["median"] <= hi and 0 <= row["faster"] <= row["within"] <= 16)
            passed = hi <= 1.30 and row["within"] >= 12
            need(s["decision"][key][cut] is passed and passed == (reader == "R0"))
    need(s["decision"]["all"] is (reader == "R0"))


def implementation(s, baseline):
    """Reconcile the new paired trial using its own clocks and order strata."""
    need(s["pairs"] == 16 and s["requests"] == 32 and s["targets_per_arm"] == 16 * 33
         and s["errors"]["byte_differences"] == s["errors"]["between"] == 0)
    for key in ARMS:
        path = s["paths"][key]
        need(all(path[k] == baseline[k] for k in ("accuracy", "mean_nll", "hits", "index_bytes")))
        close(path["nll"] / 528, path["mean_nll"])
    flags = []
    for cut in ("8", "release"):
        row = s["clocks"]["cpu"][cut]
        lo, hi = row["ci975"]
        need(0 < lo <= row["median_pair_ratio"] <= hi)
        parts = [row["by_first"][key] for key in ARMS]
        counts = ("optimized_faster", "original_faster", "ties")
        for item, n in ((row, 16), (parts[0], 8), (parts[1], 8)):
            need(item["pairs"] == n and sum(item[k] for k in counts) == n
                 and all(type(item[k]) is int and item[k] >= 0 for k in counts))
            close(item["ratio"], item["original"]["total_ns"] / item["optimized"]["total_ns"])
        need(all(row[k] == sum(x[k] for x in parts) for k in counts))
        for k in ARMS:
            need(row[k]["total_ns"] == sum(x[k]["total_ns"] for x in parts))
        flags.append((lo > 1., row["optimized_faster"] >= 12))
    need(flags == [(False, False), (True, True)] and s["local_cpu_improvement"] is False)


def quality(report):
    """Reconstruct the joint family from the released standard deviations."""
    s, audit = report["comparison"], report["independent"]
    rows = s["effects"]
    need(s["documents"] == 64 and s["targets"] == 64 * 256 == report["integrity"]["predictions"]
         and report["integrity"]["index_bytes"] == INDEX["R0"]
         and s["seed"] == 177313 and s["draws"] == 20000 and len(rows) == audit["effects"] == 13
         and audit["constant"] == 0 and 0 <= audit["maximum"] <= 1.e-12)
    close(s["critical"], audit["critical"])
    levels = {r["path"]: r for r in s["losses"]}
    need(len(levels) == len(s["losses"]) == 8)
    for r in levels.values():
        need(set(r["domains"]) == set(r["by_domain"]) == {"English", "Chinese", "math", "QA"}
             and sum(r["by_domain"].values()) == r["correct"] and 0 <= r["correct"] <= 16384)
        close(r["mean"], math.fsum(r["domains"].values()) / 4)
    pairs = (("GL", "R0"), ("GR", "R0"), ("C", "R0"), ("GL", "S0"), ("GS", "S0"),
             ("GL", "F0"), ("GF", "F0"), ("S0", "F0"), ("F0", "R0"))
    for i, e in enumerate(rows):
        need(not e["descriptive"] and e["sd"] > 0 and e["wins"] + e["losses"] + e["ties"] == 64)
        close(e["mean"], math.fsum(e["domains"].values()) / 4)
        for sign, limit in zip((-1, 1), e["simultaneous"], strict=True):
            close(limit, e["mean"] + sign * s["critical"] * e["sd"])
        if i < len(pairs):
            a, b = pairs[i]
            need((e["left"], e["right"]) == (a, b)
                 and e["fixed"] - e["broken"] == levels[b]["correct"] - levels[a]["correct"])
            close(e["mean"], levels[a]["mean"] - levels[b]["mean"])
        else:
            need(e["segment"] == ("early", "late", "far", "unseen")[i-9]
                 and (e["left"], e["right"]) == pairs[0])
    close(rows[0]["mean"], (rows[9]["mean"] + 7 * rows[10]["mean"]) / 8)

    def gain(i, threshold):
        return rows[i]["mean"] >= threshold and rows[i]["simultaneous"][0] > 0

    checks = dict(lexical=gain(0, .010), calibrated=gain(2, .010),
                  retention=rows[1]["simultaneous"][0] > -.020,
                  hits=levels["R0"]["correct"] >= levels["GL"]["correct"])
    need(s["checks"] == dict(**checks, primary=all(checks.values()), revision=gain(8, .002)))
    need(levels["R0"]["correct"] == levels["GL"]["correct"]
         and not any(checks[k] for k in ("lexical", "calibrated", "retention"))
         and rows[1]["simultaneous"][0] < -.020)


def validate(d):
    need(set(d) == set(SOURCES))
    provenance(d)
    first, pair, last = (d[name]["summary"] for name in (GR, PAIR, R0))
    trial(first, "GR")
    trial(last, "R0")
    for key in (*CONTROLS, "GL"):
        for field in ("accuracy", "mean_nll", "hits", "index_bytes"):
            need(first["paths"][key][field] == last["paths"][key][field])
    need(pair["errors"] == d[PAIR]["max_error"])
    implementation(pair, first["paths"]["GR"])
    quality(d[SCORE])
    # Per-history ratios and bootstrap draws are unavailable. Pin their released
    # estimates as well, including after any in-memory changes by a caller.
    need(all(digest(d[key], key == SCORE) == pin for key, pin in SOURCES.items()))


def estimate(point, bounds, digits=4, sign=1):
    lo, hi = sorted(sign * v for v in bounds)
    return rf"\({sign * point:.{digits}f}\,[{lo:.{digits}f},{hi:.{digits}f}]\)"


def render(d):
    validate(d)
    replacements, rows = {}, []
    for name, path in ((GR, "GR"), (R0, "R0")):
        s = d[name]["summary"]
        seconds = s["paths"][path]["cpu"]["prefill"]["median"] / 1e9
        replacements[path + "_SECONDS"] = f"{seconds:.3f}"
        for control in CONTROLS:
            key = path + "/" + control
            cells = [s["ratios"]["cpu"][key][cut] for cut in CUTS]
            rows.append(" & ".join([key] + [estimate(c["median"], c["ci9875"], 3) for c in cells])
                        + r" \\")
    replacements["ROWS"] = "\n".join(rows)
    times = d[R0]["summary"]["ratios"]["cpu"]
    overhead = [100 * (times["R0/" + c][k]["median"] - 1.) for c in CONTROLS for k in CUTS]
    replacements["OVERHEAD"] = rf"{min(overhead):.1f}--{max(overhead):.1f}\%"
    for cut, label in (("8", "EIGHT"), ("release", "RELEASE")):
        cell = d[PAIR]["summary"]["clocks"]["cpu"][cut]
        replacements[label] = estimate(cell["median_pair_ratio"], cell["ci975"])
        replacements["WINS_" + label] = str(cell["optimized_faster"])
    s = d[SCORE]["comparison"]
    for i, label, sign in ((0, "LEXICAL", 1), (1, "EXCESS", -1), (2, "COPY", 1)):
        row = s["effects"][i]
        replacements[label] = estimate(row["mean"], row["simultaneous"], sign=sign)
    replacements["HITS"] = f"{next(r['correct'] for r in s['losses'] if r['path'] == 'R0'):,}"
    text = TEMPLATE.read_text()
    for name, value in replacements.items():
        token = "@" + name + "@"
        need(text.count(token) == 1)
        text = text.replace(token, value)
    return text


def verify():
    need(TEX.read_bytes() == render(load()).encode())


if __name__ == "__main__":
    print(render(load()), end="")
