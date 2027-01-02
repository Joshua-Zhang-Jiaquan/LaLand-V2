"""Reproduce public tables and check pooled and domain arithmetic without private records."""

import hashlib
import json
import math
from pathlib import Path

import sketch_decomposition
import sketch_report


ROOT = Path(__file__).resolve().parent
RESULT = "2f883b147d1621e26228bcfa4ef9fa87aa2616af3d4434560227b7d772b1cd43"
DOMAINS = ("English", "Chinese", "math", "QA")
PAIRS = ("FF-RF", "FR-RR", "PF-RF", "PR-RR", "FF-FR", "RF-RR",
         "L4-L", "S4-S", "F4-FF", "R4-RR")
PRIMARY = (("native", "R"), ("calibrated", "R"), ("L", "S"), ("S", "F"),
           ("S", "R"), ("F", "R"), ("R", "contextual"))


def require(ok):
    if not ok:
        raise ValueError("bounded reader release mismatch")


def close(actual, expected):
    require(math.isclose(actual, expected, abs_tol=2.e-12, rel_tol=0.))


def part(row, domain):
    return row if domain is None else row["domains"][domain]


def gain(row, domain):
    return row["mean"] if domain is None else row["domains"][domain]


def intervals(summary, count):
    require(summary["documents"] == 64 and summary["targets"] == 16384)
    require(summary["seed"] == 177313 and summary["draws"] == 20000)
    require(len(summary["effects"]) == count and summary["critical"] > 0)
    for row in summary["effects"]:
        require(row["sd"] > 0 and row["descriptive"] is False)
        close(row["mean"], math.fsum(row["domains"][d] for d in DOMAINS) / 4)
        for sign, end in zip((-1, 1), row["simultaneous"], strict=True):
            close(end, row["mean"] + sign * row["sd"] * summary["critical"])
    for row in summary["readers"].values():
        require(row["hits"] == sum(row["domains"][d]["hits"] for d in DOMAINS))
        close(row["nll"], math.fsum(row["domains"][d]["nll"] for d in DOMAINS) / 4)
        for d in (None, *DOMAINS):
            x = part(row, d)
            require(x["targets"] == (16384 if d is None else 4096))
            close(x["hit_rate"], x["hits"] / x["targets"])


def primary(summary):
    intervals(summary, 7)
    readers = summary["readers"]
    for (left, right), row in zip(PRIMARY, summary["effects"], strict=True):
        require((row["left"], row["right"]) == (left, right))
        for d in (None, *DOMAINS):
            close(gain(row, d), part(readers[left], d)["nll"] - part(readers[right], d)["nll"])
    for row in readers.values():
        for d in (None, *DOMAINS):
            x = part(row, d)
            diff = x["hits"] - part(readers["native"], d)["hits"]
            require(x["wins"] - x["regressions"] == diff)
            close(x["hit_change_pp"], 100 * diff / x["targets"])
    _, cal, _, _, _, feedback, gap = summary["effects"]
    require(summary["checks"] == dict(
        feedback=feedback["mean"] >= .002 and feedback["simultaneous"][0] > 0.,
        calibrated=cal["mean"] >= .01 and cal["simultaneous"][0] > 0.,
        retention=gap["simultaneous"][1] < .05))


def decomposition(summary, reference):
    intervals(summary, 13)
    rows = summary["effects"]
    require(tuple(r["contrast"] for r in rows[:10]) == PAIRS)
    for d in (None, *DOMAINS):
        r = {k: part(v, d) for k, v in summary["readers"].items()}
        for name, key in (("L", "L"), ("S", "S"), ("FF", "F"), ("RR", "R")):
            y = part(reference["readers"][key], d)
            require(r[name]["hits"] == y["hits"])
            close(r[name]["nll"], y["nll"])
        values = [gain(row, d) for row in rows]
        for key, value in zip(PAIRS, values[:10], strict=True):
            a, b = key.split("-")
            close(value, r[a]["nll"] - r[b]["nll"])
        close(values[10], values[9] - values[8])
        shapley = summary["shapley"]
        close(gain(shapley["address"], d), (values[0] + values[1]) / 2)
        close(gain(shapley["weights"], d), (values[4] + values[5]) / 2)
        close(gain(shapley["total"], d), r["FF"]["nll"] - r["RR"]["nll"])
        close(gain(shapley["total"], d), gain(shapley["address"], d) + gain(shapley["weights"], d))
        coverage = summary["coverage"]
        n = sum(part(coverage[k], d)["targets"] for k in ("early", "recent", "unseen"))
        require(n == r["RR"]["targets"])
        group = part(summary["diagnostics"][-1]["groups"]["early"], d)
        require(group["targets"] == part(coverage["early"], d)["targets"])
        close(values[11], group["gain"] * group["targets"] / n)
    positive = [e["simultaneous"][0] > 0 for e in rows]
    require(summary["checks"] == dict(address=all(positive[:4]),
                                      distant_lookup=positive[9] and positive[11]))


def check(data):
    p, q, original = data["primary"], data["intervention"], data["original"]
    primary(p)
    primary(original)
    decomposition(q, p)
    require(p["checks"] == original["checks"])
    for k, row in p["readers"].items():
        require(row["hits"] == original["readers"][k]["hits"])
        close(row["nll"], original["readers"][k]["nll"])
    for study, other in zip((p, q), data["crosschecks"], strict=True):
        close(study["critical"], other["critical"])
        require(len(study["effects"]) == other["effects"] and other["maximum"] <= 1.e-12)
    fix, prefix, counts = data["precision"], data["prefix"], data["counts"]
    require(prefix["mutations"] == 448 and prefix["comparisons"] == 180480)
    require(prefix["maximum_error"] <= 2.e-12 and prefix["native_mass_error"] <= 2.e-10)
    require(counts["targets"] == 16384 and counts["code_changes"] == data["controls"]["changed_addresses"])
    require(fix["targets"] == 10 * counts["targets"] and fix["heads_compared"] == 2 * fix["same_postings"])
    require(max(fix["maximum"].values()) <= 1.e-12 and max(fix["maximum_primary"].values()) <= 1.e-12)
    for key, bounds in zip("LSFR", (32, 64, 96, 96), strict=True):
        x = data["controls"]["controls"][key]
        require(x["postings"] <= bounds * 16384 and x["maximum_candidates"] <= bounds + 15)
        require(x["index_bytes"] == 7424072 and x["probability_repairs"] == 0)


def by_repetition(data):
    """Account for the observed gap on identical accepted targets. Descriptive only."""
    def load(name, digest):
        raw = (ROOT.parent / name / "result.json").read_bytes()
        require(hashlib.sha256(raw).hexdigest() == digest)
        return json.loads(raw)

    source = "b0af748d8fc1810f57c0b4226846b5a7bcc7c033a35962b986200dfa7703d55e"
    context = load("context_trial", source)
    mass = load("mass_feedback", "95a26b87282d7bd7c7827db68142416fedc0cb1f3282b0b11c9bc09a90e00228")
    strata = load("history_strata", "637525cac0577434aa34e308a0dd3bdc8bfa0c4e061d9e83dc91d735fc68c94c")
    require(strata["frozen"] == mass["frozen"] == source)
    require(context["checkpoint"] == data["binding"]["model"])
    require(context["target_hash"] == data["binding"]["targets"])
    require(int(context["step"]) == data["binding"]["step"] == 11778)
    panel = data["primary"]
    r, c = (panel["readers"][k] for k in ("R", "contextual"))
    for key in ("native", "calibrated", "contextual"):
        close(panel["readers"][key]["nll"], context["results"]["nll"][key])
        require(panel["readers"][key]["hits"] == context["results"]["change"][key]["correct"])
    original, = (x for x in mass["comparison"]["levels"]
                 if x["reader"] == "contextual" and x["policy"] == "original")
    unseen, = (x for x in strata["forecasts"]["contributions"]
               if x["left"] == "native" and x["right"] == "contextual" and x["group"] == "unseen")
    repeated = panel["diagnostics"]["R"]["repeated"]
    size, seen, novel = panel["targets"], repeated["targets"], unseen["targets"]
    require(seen + novel == size)
    close(novel / size, mass["comparison"]["observed_novelty"]["mean"])
    close(original["loss"]["mean"], c["nll"])
    for d in DOMAINS:
        close(original["loss"]["domains"][d], c["domains"][d]["nll"])
        close(original["points"]["domains"][d], c["domains"][d]["hit_rate"] * 100)
    seen_native = repeated["hits"] - repeated["wins"] + repeated["regressions"]
    new_native = panel["readers"]["native"]["hits"] - seen_native
    new_c = new_native + unseen["corrected"] - unseen["regressed"]
    new_r = r["hits"] - repeated["hits"]
    new_r_loss = (size * r["nll"] - seen * repeated["nll"]) / novel
    new_c_loss = original["unseen_loss"]
    seen_c_loss = (size * c["nll"] - novel * new_c_loss) / seen
    summary = [
        ("repeat", seen, repeated["nll"], seen_c_loss, repeated["hits"], c["hits"] - new_c),
        ("unseen", novel, new_r_loss, new_c_loss, new_r, new_c),
    ]
    close(sum(n * (x - y) / size for _, n, x, y, _, _ in summary), r["nll"] - c["nll"])
    require(sum(a - b for _, _, _, _, a, b in summary) == r["hits"] - c["hits"])
    for name, n, x, y, a, b in summary:
        require(0 <= a <= n and 0 <= b <= n and min(x, y) >= 0)
        print(f"{name} {n:,}  {x:.6f}  {y:.6f}  {a:,}  {b:,}  {n * (x-y)/size:+.6f}")


def release():
    raw = (ROOT / "result.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == RESULT)
    data = json.loads(raw)
    for key, path in (("fit", "sketch_fit/frozen.json"), ("layout", "sketch_layout/__init__.py")):
        require(hashlib.sha256((ROOT.parent / path).read_bytes()).hexdigest() == data["binding"][key])
    check(data)
    by_repetition(data)
    for name, text in (("PRIMARY", sketch_report.render(data["primary"])),
                       ("INTERVENTION", sketch_decomposition.render(data["intervention"]))):
        require((ROOT / (name + ".md")).read_bytes() == (text.rstrip() + "\n").encode())


if __name__ == "__main__":
    release()
    print("Checked public records, 20 joint comparisons and both tables.")
