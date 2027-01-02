"""Verify and typeset the inverse, signed error and sparse student comparisons."""

from hashlib import sha256
import json
from math import fsum

from cycle_four_records import BASE, ROOT, need
import ridge_records as ridge

TEX = ROOT / "results/streaming.tex"
TEMPLATE = ROOT / "streaming_template.tex"
INV, TIME, ERROR, STUDENT = (
    f"{name}/result.json" for name in ("ridge_inverse", "ridge_inverse_cost",
                                      "signed_error", "list_student"))
PLANS = {k: k.replace("result.json", "DESIGN.md") for k in (INV, TIME, ERROR, STUDENT)}
FIT = {k: k.replace("result.json", "registration.json") for k in (ERROR, STUDENT)}
VAL = {k: k.replace("result.json", "training-validation.json") for k in (ERROR, STUDENT)}
SOURCES = {
    PLANS[INV]: "e95f573b4ffce7d17ccba772eeaf4293e4bbca562f35605d767e0766164e33a1",
    INV: "62157865ca35e2d50a634dfc683a84e1ef4c3584f58690de6baa821baecc6829",
    PLANS[TIME]: "438c7b3114192e5b64064898745981c07e068d7ebf0b0ba75fcdfc38242ac4f7",
    TIME: "311cfb6365bd3c7cffb4297dee3ba9abbc14691cf04f51d4e2758a71d4b882a1",
    PLANS[ERROR]: "abaf4be73ad764fa56609bcccf40cf5c64105e599f058dea61c0add5a440b5f0",
    FIT[ERROR]: "bf70cc4a6640fb4ac1a62d195b5d412dcacee77a4563412390c34dd3910ea815",
    VAL[ERROR]: "fcc9e8a162e87e250455c3eeda13389827ee0df9760a96abec950e7febbdff91",
    ERROR: "0915df1abbd847bd5add71ed389e5b6c3ce23e02a3370e5c6e246d189b9aaaa6",
    PLANS[STUDENT]: "8032254e880bf45f4f1846957c231f13a801051e0097c8abf5d9c56564f19edf",
    FIT[STUDENT]: "850dde8e7bbb88474bc41f293a38e972df9508b46fdc6b0a6798a8d0d86dec88",
    VAL[STUDENT]: "68cbb69b3aed0dd38395d3dbb59446d0fc38ef1893be462984370856863e9ff0",
    STUDENT: "517fdbf75b5af94a855a0cf8b97188733861e4ec25b09025efb0506b13ade0df",
}
SHARED = {ridge.FIT, ridge.VAL, ridge.PRIOR, ridge.RESULT, ridge.COST}
CLOCK_ROWS = ("E", "C2", "I0", "I1")
# Study-specific names avoid conflating the vector M with the student M.
LOSS_ROWS = (
    (INV, "I0", "E", "I0", "E"),
    (INV, "I1", "E", "I1", "E"),
    (INV, "I0", "I1", "I0", "I1"),
    (ERROR, "E", "L", "E", "scalar"),
    (ERROR, "E", "M", "E", "vector"),
    (ERROR, "L", "M", "Scalar", "vector"),
    (ERROR, "P", "M", "Refitted shift", "vector"),
    (ERROR, "A", "M", "Fixed shift", "vector"),
    (STUDENT, "S", "M", "Hard labels", "student"),
    (STUDENT, "A", "M", "Mass control", "student"),
    (STUDENT, "O", "M", "O", "student"),
)


def pins():
    return {**SOURCES, **{k: ridge.SOURCES[k] for k in SHARED}}


def load():
    data = {}
    for key, pin in pins().items():
        raw = (BASE / key).read_bytes()
        need(sha256(raw).hexdigest() == pin)
        data[key] = json.loads(raw) if key.endswith(".json") else raw.decode()
    return data


def provenance(d):
    scopes = {
        INV: ("n₀/(4d) = 63", "Sherman–Morrison", "p − δ Bₜ p", "original E head"),
        ERROR: ("pre-emission key", "read it before", "latest signed error", "cyclically", "56 parameters"),
        STUDENT: ("40-feature reader", "one S search", "retains native odds", "candidate-specific tilts"),
    }
    for study, phrases in scopes.items():
        need(all(phrase in " ".join(d[PLANS[study]].split()) for phrase in phrases))
    old, prior = d[ridge.COST], d[ridge.PRIOR]
    inv, time, error, student = (d[k] for k in (INV, TIME, ERROR, STUDENT))
    for study in (inv, time, error, student, old, d[ridge.RESULT]):
        need(study["panel_digest"] == prior["panel_digest"]
             and study["linked_targets"] == prior["linked_targets"])
    need(inv["binding"]["prior"] == old["binding"] and inv["binding"]["archive"] == old["records"]
         and inv["binding"]["sources"][ridge.COST] == ridge.SOURCES[ridge.COST]
         and time["binding"]["previous"] == inv["binding"]
         and time["binding"]["history"] == inv["records"]
         and time["binding"]["sources"][INV] == SOURCES[INV]
         and time["binding"]["panel"] == inv["panel_digest"]
         and time["binding"]["suffix"] == inv["linked_targets"])
    for k in (INV, TIME):
        need(d[k]["binding"]["sources"][PLANS[k]] == SOURCES[PLANS[k]])
    for k in (ERROR, STUDENT):
        h = d[k]["binding"]
        need(h["registration"] == SOURCES[FIT[k]] and h["training_validation"] == SOURCES[VAL[k]]
             and h["step"] == prior["binding"]["step"] == 11778
             and h["seed"] == prior["binding"]["seed"] == 42 and h["positions"] == 10**10)
    need(error["binding"]["previous"] == student["binding"]["prior"] == ridge.SOURCES[ridge.PRIOR]
         and error["binding"]["model"] == "F2" and error["binding"]["suffix"] == 256
         and student["binding"]["suffix"] == prior["linked_targets"]
         and student["binding"]["panel"] == prior["panel_digest"])
    fit, soft = d[FIT[ERROR]], d[FIT[STUDENT]]
    source, teacher = fit["header"]["prior"], soft["targets"]
    v, diag = d[VAL[ERROR]], d[VAL[STUDENT]]["source"]
    need(fit["binding"] == sha256(ridge.encoded(fit["header"]) + b"\n").hexdigest()
         and source["source"][ridge.FIT] == ridge.SOURCES[ridge.FIT]
         and source["E"] == d[ridge.FIT]["modes"]["E"]["coefficients"]
         and source["S"] == teacher["weights"] and source["model"] == teacher["model"]
         == student["binding"]["model"] and source["fitting"] == teacher["fit"] == 192
         and source["validation"] == v["documents"] == diag["documents"] == 48
         and source["order"] == v["binding"]["order"] == diag["inputs"]
         and v["binding"]["prior"] == ridge.SOURCES[ridge.VAL]
         and v["panel"] == d[ridge.VAL]["panel"] != error["panel_digest"]
         and v["binding"]["registration"] == SOURCES[FIT[ERROR]]
         and diag["registration"] == SOURCES[FIT[STUDENT]]
         and diag["positions"] == v["targets"] == 48 * 256)
    need(source["source"][PLANS[ERROR]] == SOURCES[PLANS[ERROR]]
         and teacher["sources"][PLANS[STUDENT]] == student["binding"]["design"] == SOURCES[PLANS[STUDENT]]
         and fit["header"]["features"] == 56 and fit["header"]["penalty"] == soft["l2"] == .0001)
    for path in "DLWYPM":
        m = fit["modes"][path]
        need(m["arm"] == path and m["rank"] == 56 and m["status"] == 0
             and m["inputs"]["targets"] == source["combined_targets"]
             and m["inputs"]["labels"] == teacher["positions"] == 192 * 256)
        ridge.close(m["objective"], m["train_nll"] + .5 * soft["l2"] * m["norm"] ** 2)
    for path, alpha in zip("SNAMQ", (0., .5, .5, .5, 1.), strict=True):
        m = soft["details"][path]
        need(m["status"] == 0 and m["alpha"] == alpha and m["positions"] == 192 * 256
             and m["entries"] == source["support"] and m["name"] == path
             and m["coefficients"] == student["binding"]["weights"][path])
    need(inv["verification"]["listed"] == time["entries"] == old["entries"]
         == error["work"]["entries"] == student["verification"]["entries"]
         and error["work"]["prefix"] == student["verification"]["repeat_S"] == 0
         and error["work"]["oracle"] < 1e-12)


def contrasts(record, count):
    """Reconstruct all unmasked paired means, transitions and family intervals."""
    s = record["comparison"]
    ridge.family(s, record["independent"], count)
    levels = {r["path"]: r for r in s["losses"]}
    for row in levels.values():
        ridge.close(row["mean"], fsum(row["domains"].values()) / 4)
        need(row["correct"] == sum(row["by_domain"].values()))
    effects = {}
    for e in s["effects"]:
        pair = e["left"], e["right"]
        if "group" in e:
            # The last two student rows condition on a subgroup of S versus M.
            g = effects[pair]["groups"][e["group"]]
            need(e["denominator"] == ridge.N and e["targets"] == g["targets"])
            ridge.close(e["mean"], g["contribution"])
            continue
        left, right = map(levels.get, pair)
        need(pair not in effects and left and right)
        ridge.close(e["mean"], left["mean"] - right["mean"])
        need(e["fixed"] - e["broken"] == right["correct"] - left["correct"])
        for language in ridge.DOMAINS:
            ridge.close(e["domains"][language], left["domains"][language] - right["domains"][language])
        effects[pair] = e
    return levels, effects


def timing(d):
    cost = d[TIME]
    b, s = cost["binding"], cost["clocks"]
    need(b["paths"] == ["C2", "I0", "I1", "E"] and b["cuts"] == ["trace", "score"]
         and b["units"] == "ns" and b["threads"] == 1 and b["group"] == s["documents"] == 64
         and b["repeats"] == s["repetitions"] == 8 and s["primary"] == "cpu/score/I1/E"
         and s["draws"] == 20000 and s["seed"] == 177313
         and cost["verification"] == dict(absolute=0., verified=168, intervals=24))
    plan = " ".join(d[PLANS[TIME]].split())
    for phrase in ("Create a fresh memory", "one CPU numerical thread", "median of eight calls",
                   "prompt construction including the inverse", "all 256 chronological reads",
                   "accepted-token writes", "batched probability readout with greedy decisions",
                   "Exclude tokenization, neural computation, projection to unit keys, candidate generation",
                   "95% percentile interval", "48 of 64 histories"):
        need(phrase in plan)
    cpu = s["clocks"]["cpu"]
    score = cpu["score"]
    for arm in CLOCK_ROWS:
        x = score["paths"][arm]
        need(0 < cpu["trace"]["paths"][arm]["median_ns"] < x["median_ns"] <= x["p95_ns"]
             and len(x["position_ns"]) == 4)
        if arm != "E":
            r = score["ratios"][arm + "/E"]
            lo, hi = r["ci95"]
            need(0 < lo <= r["median"] <= hi < 1 and r["faster"] == 64)
    primary = score["ratios"]["I1/E"]
    need(primary["median"] <= .90 and primary["ci95"][1] < 1 and primary["faster"] >= 48
         and s["checks"] == {"median": True, "upper": True, "faster": True, "pass": True}
         and min(CLOCK_ROWS, key=lambda k: score["paths"][k]["median_ns"]) == "I0")
    return score


def decisions(d, levels, effects):
    old = {r["path"]: r for r in d[ridge.RESULT]["comparison"]["losses"]}
    for arm in ("C2", "C4", "E"):
        need(levels[INV][arm] == old[arm])
    need(levels[ERROR]["E"] == old["E"])
    for arm in ("O", "X"):
        base = d[ridge.PRIOR]["comparison"]["readers"][arm]
        ridge.close(levels[STUDENT][arm]["mean"], base["nll"])
        need(levels[STUDENT][arm]["correct"] == base["hits"])

    inv = effects[INV]
    gain, gap, change = inv["C2", "I1"], inv["I1", "E"], inv["I0", "I1"]
    v = d[INV]["verification"]
    need(v["queries"] == ridge.N and not any(v["clipped"].values())
         and 0 < v["I1"]["relative"] < v["I0"]["relative"] < 255 / 16128
         and v["I1"]["relative"] <= (255 / 16128) ** 2)
    need(gain["mean"] >= .003 and gain["simultaneous"][0] > 0.
         and 0 < gap["simultaneous"][0] < gap["simultaneous"][1] < .0001
         and gap["fixed"] == gap["broken"] == 0 and change["simultaneous"][1] < 0
         and d[INV]["comparison"]["checks"] ==
         dict(numerical=True, gain=True, gap=True, hits=True, correction=False))

    err = effects[ERROR]
    need(all(err[arm, right]["simultaneous"][0] > 0 for arm, right in
             (("E", "L"), ("E", "M"), ("W", "M"), ("Y", "M"), ("A", "M")))
         and err["P", "M"]["simultaneous"][0] < 0 < err["P", "M"]["simultaneous"][1]
         and err["L", "M"]["simultaneous"][0] < 0 < err["L", "M"]["simultaneous"][1] < .010
         and levels[ERROR]["M"]["correct"] == levels[ERROR]["L"]["correct"] > old["E"]["correct"]
         and d[ERROR]["comparison"]["checks"] ==
         dict(advance=False, practical=False, signed=True, pairing=False, below_target=True))
    storage = d[ERROR]["work"]["storage"]
    for arm, scalars in (("L", 3), ("M", 2 + 64)):
        need(storage[arm] == 2 * 248070 + 8 * 256 * 79 * scalars)

    student = effects[STUDENT]
    need(student["S", "M"]["simultaneous"][0] < 0 < student["S", "M"]["simultaneous"][1] < .010
         and levels[STUDENT]["S"]["correct"] == levels[STUDENT]["M"]["correct"]
         and all(student[x, "M"]["simultaneous"][0] > 0 and student[x, "M"]["mean"] >= floor
                 for x, floor in (("A", .005), ("N", .010)))
         and student["O", "M"]["simultaneous"][1] < 0
         and d[STUDENT]["comparison"]["checks"] ==
         dict(advance=False, hits=True, over_N=True, over_S=False, specific=True))


def validate(d):
    need(set(d) == set(SOURCES) | SHARED)
    provenance(d)
    levels, effects = {}, {}
    for key, count in ((INV, 5), (ERROR, 11), (STUDENT, 11)):
        levels[key], effects[key] = contrasts(d[key], count)
    decisions(d, levels, effects)
    score = timing(d)
    for key, pin in pins().items():
        raw = d[key].encode() if key.endswith(".md") else ridge.encoded(d[key], pretty=True) + b"\n"
        need(sha256(raw).hexdigest() == pin)
    return levels, effects, score


def interval(bounds, precision):
    lo, hi = bounds
    return rf"\([{lo:.{precision}f},{hi:.{precision}f}]\)"


def render(d):
    levels, effects, score = validate(d)
    cpu, losses = [], []
    for arm in CLOCK_ROWS:
        ms = score["paths"][arm]["median_ns"] / 1.e6
        line = f"{arm} & {levels[INV][arm]['mean']:.9f} & {ms:.3f} & "
        if arm == "E":
            line += "1 & --- & ---"
        else:
            r = score["ratios"][arm + "/E"]
            line += f"{r['median']:.6f} & {interval(r['ci95'], 6)} & {r['faster']}/64"
        cpu.append(line + r" \\")
    for key, left, right, first, second in LOSS_ROWS:
        row = effects[key][left, right]
        precision = 9 if key == INV else 6
        line = rf"{first} \(-\) {second} & \({row['mean']:+.{precision}f}\)"
        line += f" & {interval(row['simultaneous'], precision)} & {row['fixed']} & {row['broken']}"
        losses.append(line + r" \\")
    verification = d[INV]["verification"]
    storage = d[ERROR]["work"]["storage"]
    changes = {
        "CLOCK_ROWS": "\n".join(cpu), "LOSS_ROWS": "\n".join(losses),
        "TARGETS": f"{verification['queries']:,}",
        "MAX_ZERO": f"{100 * verification['I0']['relative']:.6f}",
        "MAX_ONE": f"{100 * verification['I1']['relative']:.6f}",
        "SCALAR_BYTES": f"{storage['L']:,}", "VECTOR_BYTES": f"{storage['M']:,}",
        "GAIN_HITS": str(levels[ERROR]["M"]["correct"] - levels[ERROR]["E"]["correct"]),
        "STUDENT_HITS": f"{levels[STUDENT]['M']['correct']:,}",
    }
    text = TEMPLATE.read_text()
    for key, value in changes.items():
        marker = "@" + key + "@"
        need(text.count(marker) == 1)
        text = text.replace(marker, value)
    return text


def verify():
    need(TEX.read_bytes() == render(load()).encode())


if __name__ == "__main__":
    print(render(load()), end="")
