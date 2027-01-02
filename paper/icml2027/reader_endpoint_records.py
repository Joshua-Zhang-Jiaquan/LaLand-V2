"""Check two distinct reader experiments from pinned public summaries and designs.

The checks reconstruct means, paired contrasts, simultaneous limits and decisions.
Document samples, standard deviations and critical values cannot be regenerated
from these aggregates. No training, trace loading or resampling enters this module.
"""

from hashlib import sha256
from itertools import product
import json
import math

from cycle_four_records import BASE, ROOT, need

TEX = ROOT / "results/reader_endpoint.tex"
TEMPLATE = ROOT / "reader_endpoint_template.tex"
QUERY, PAIR = "query_blend/result.json", "relay_pair/step-25344/summary.json"
SCREEN = "../../results/icml2027/cycle-four/relay9-25344/summary.json"
QPLAN, RPLAN, WPLAN = (name + "/DESIGN.md" for name in ("query_blend", "relay_pair", "width_trial"))
SOURCES = {
    QUERY: "f542e897ba06505c40d2f4ce83a68e7d1005bfc27b3b4237944d49cd75fa0304",
    PAIR: "5287cf457e3345f535cf11d3e62847bb363b4a8bcafd52cd0e73e7d79d77d527",
    SCREEN: "d8a7fa6ec59c931b927b46b65148e67035ae6e07f6a270de3945559d3fbb5614",
    QPLAN: "0df4c985608dc19373322b12e59dbce3143a0f0189bd7b36cafea02c534e6a5a",
    RPLAN: "72da6f233b3e6f2fe30a7a34011c96fc34b71065689f49e14c4a3774e111a1d9",
    WPLAN: "3280509b3e713f127454047c0f71ebbf6a9764e8cd917b8cc5327b801ccda0f3",
}
CONTEXT, PROFILE = "context_trial/result.json", "query_profile/result.json"
HEADS, PRIOR = "mixture_transfer/mix-heads.json", "mixture_transfer/mix-dense-primary.json"
SHARED_PINS = {
    CONTEXT: "b0af748d8fc1810f57c0b4226846b5a7bcc7c033a35962b986200dfa7703d55e",
    PROFILE: "405a50e83698bca687b7bbe5b5c99106ad69ebef5113d798b714c9260f0dbd46",
    HEADS: "edee89dad2d4765718821fb4d19e912b520d2dd0bcea37ddd0ca70cb17885bca",
    PRIOR: "43ff40cf450dd8d9603294323f6f840251a726a1fb505b9336ebeb60eef1708b",
}
SHARED = set(SHARED_PINS)
N = 64 * 256
DOMAINS = ("English", "Chinese", "math", "QA")
ARMS = ("plain", "confidence", "follow", "credit")
REFS = ("contextual", "context_alternative", "calibrated")
SPARSE = ("credit.initial", "credit.final", "plain.initial", "plain.final")
MIX = tuple("mix." + k for k in SPARSE)
VIEWS = tuple(product(("single", "intact"), ("contextual", *SPARSE, *MIX)))
CI, CF, PI, PF = MIX
DUAL = ("contextual", CF, CI, PF, PI)
SINGLE = (("contextual", CF), (PF, CF), (CI, CF), ("credit.final", CF), (PI, PF))
LABELS = (*(f"D({k})" for k in DUAL), f"D({CF}) − D(contextual)", f"D({CF}) − D({PF})",
          *(f"Single {a} → {b}" for a, b in SINGLE))


def load():
    data = {}
    for name, pin in (SOURCES | SHARED_PINS).items():
        raw = (BASE / name).read_bytes()
        need(sha256(raw).hexdigest() == pin)
        data[name] = json.loads(raw) if name.endswith(".json") else raw.decode()
    return data


def number(x):
    need(type(x) in (int, float) and math.isfinite(x))
    return x


def close(a, b, tol=2e-12):
    need(abs(number(a)-number(b)) <= tol)


def count(x, n=N):
    need(type(x) is int and 0 <= x <= n)
    return x


def means(row):
    need(set(row["domains"]) == set(DOMAINS))
    values = [number(row["domains"][g]) for g in DOMAINS]
    close(row["mean"], math.fsum(values)/4)
    return [row["mean"], *values]


def band(row, critical):
    left, right = map(number, row["pointwise"])
    mu, sd = number(row["mean"]), number(row["sd"])
    need(row["descriptive"] is False and sd > 0 and number(critical) > 0)
    lo, hi = row["simultaneous"]
    close(lo, mu-critical*sd)
    close(hi, mu+critical*sd)
    need(lo <= left <= mu <= right <= hi)
    for name in ("pointwise", "simultaneous"):
        if name+"_includes_zero" in row:
            a, b = row[name]
            need(row[name+"_includes_zero"] is (a <= 0 <= b))


def signs(pos, zero, neg, docs, value, scale=0, limit=256):
    need(sum(count(x, docs) for x in (pos, zero, neg)) == docs)
    need((value <= 0 or pos) and (value >= 0 or neg) and (pos or neg or value == 0))
    if scale:
        net = value*docs*256/scale
        close(net, round(net))
        need(pos-limit*neg <= net <= limit*pos-neg)


def align(data):
    q, d, r, x, p, h = (data[k] for k in (QUERY, PAIR, SCREEN, CONTEXT, PROFILE, HEADS))
    w = d["work"]
    need(d["version"] == 1 and w == r["work"] and d["reference"] == SHARED_PINS[CONTEXT])
    need(x["split"] == "development" and (x["step"], x["seed"], x["positions_trained"]) ==
         (11778, 42, 10_000_000_000) and x["results"]["domain_counts"] == [16]*4)
    need(x["checkpoint"] == w["checkpoint"] ==
         "1b8ba7e38e901de706ecb6e195def900448269bbdb3c4d4db685cbd8920559a5")
    need(q["linked_targets"] == p["linked_targets"] == x["target_hash"] == w["targets"] ==
         "b3f2dfcceaaa136553b8755f9e5b7d0d74e98ad469f3908dede69779f44db772")
    # The joint packet and the query study have different panel manifests.
    need(q["panel_digest"] == p["panel_digest"] ==
         "f437ea474c7c73c4ac3ee4ff7ea3d2e1ca56430ec136b69ebcb469181ee38501")
    need(w["panel"] == "cde8749feb36bb80dddebb76df78f1f7c10eebf7be2788bdc1b89d3853a5d766"
         and w["manifest"] == "3f9235ece35f1de17ac37a958bbc63456587c5fe0c852966d607fed5c36bc3ea")
    pins = q["bindings"]
    need(pins["source"] == SHARED_PINS[PROFILE] and pins["metadata"] == SHARED_PINS[HEADS]
         and pins["reported"] == SHARED_PINS[PRIOR] and pins["parameters"] == "frozen 4 x 46338")
    need(sha256(json.dumps(h, separators=(",", ":")).encode()).hexdigest() == pins["metadata"])
    need(set(h["heads"]) == set(ARMS) and len(set(h["heads"].values())) == 4 and h["params"] == 46338)
    need(pins["receipts"] == {k:p["input_receipts"][k] for k in ("F2-16", "F2single-16")}
         and pins["receipts"]["F2-16"] == x["score_receipts"])
    need(q["support"]["documents"] == 64 and q["support"]["targets"] == N)
    need("step 4,096" in data[QPLAN] and "0.75 times contextual" in data[QPLAN]
         and "strictly below 0.001" in data[QPLAN] and "at least 0.01" in data[QPLAN])
    need("final common step" in data[RPLAN] and "25,344" in data[RPLAN]
         and "second external correction" in data[RPLAN] and "repeated ordinary packets" in data[RPLAN])
    need("20,000 draws" in data[WPLAN] and "PCG64 seed 177313" in data[WPLAN])


def query_levels(data):
    q, profile, old = data[QUERY], data[PROFILE], data[PRIOR]
    checks = q["guards"]
    need(0 <= checks["loss"] <= 3e-6 and 0 <= checks["mass"] <= 5e-6
         and checks["witness"] == [dict(checked_rows=126, equal=True, outputs=8, pivot=125)]*2)
    need(old["reader"] == "credit.final" and old["documents"] == 64)
    rows = q["comparison"]["levels"]
    need(tuple((r["mode"], r["path"]) for r in rows) == VIEWS)
    levels = dict(zip(VIEWS, rows))
    for (mode, path), r in levels.items():
        nll, acc = means(r["loss"]), means(r["hit"])
        need(min(nll) >= 0 and 0 <= min(acc) <= max(acc) <= 1 and count(r["correct"]) == acc[0]*N)
        for hit in acc[1:]:
            need(hit*N/4 == int(hit*N/4))
        if path == "contextual":
            prior, = [v for v in profile["comparison"]["losses"] if
                    (v["reader"], v["width"], v["arm"]) == (path, 16, mode)]
            need(prior["correct"] == r["correct"])
            for a, b in zip(nll, means(prior)):
                close(a, b, 3e-6)
        if mode == "intact" and path in ("contextual", "credit.final", *MIX):
            key = "credit.final.sparse" if path == "credit.final" else path.removeprefix("mix.")
            earlier = old["records"][key]
            close(nll[0], earlier["nll"], 3e-6)
            need(r["correct"] == earlier["right"])
    return levels


def query_effects(data, levels, metric):
    q = data[QUERY]
    family = q["comparison"][metric]
    check = q["independent"][metric]
    need((family["documents"], family["targets"], family["draws"], family["seed"]) ==
         (64, N, 20000, 177313) and check["constant"] == 0 and check["effects"] == 12
         and 0 <= check["maximum"] <= 2e-12)
    close(check["critical"], family["critical"])
    hit = metric == "hit"
    rows = family["effects"]
    need(tuple(r["contrast"] for r in rows) == LABELS)
    vals = []
    for i, r in enumerate(rows):
        if i in (5, 6):
            a, b = vals[1], vals[0 if i == 5 else 3]
            if hit:
                need(r["fixed"] is None and r["broken"] is None)
        else:
            if i < 5:
                before, after = levels["single", DUAL[i]], levels["intact", DUAL[i]]
            else:
                before, after = (levels["single", k] for k in SINGLE[i-7])
            a, b = means(before[metric]), means(after[metric])
            if hit:
                a, b = b, a
                gain, lost = count(r["fixed"]), count(r["broken"])
                common = before["correct"]-lost
                need(common == after["correct"]-gain and 0 <= common <= N-gain-lost)
        actual = means(r)
        for value, left, right in zip(actual, a, b, strict=True):
            close(value, left-right)
        vals.append(actual)
        signs(r["wins"], r["ties"], r["losses"], 64, r["mean"], int(hit), 512 if i in (5, 6) else 256)
        band(r, family["critical"])
    return rows


def query_precision(q, levels, rows):
    result = q["precision"]
    a = result["audit"]
    need(count(a["negative_count"]) == 2 and a["max_mass_error"] == q["guards"]["mass"])
    need([(r["mode"], r["path"]) for r in a["views"]] == list(VIEWS))
    lifts = []
    for v, key in zip(a["views"], VIEWS):
        count(v["negative_count"])
        close(v["raw_mean"], levels[key]["loss"]["mean"])
        close(v["clamped_mean"], v["raw_mean"]+v["mean_lift"], 1e-15)
        if key in {("single", "credit.initial"), ("intact", "plain.initial")}:
            need(v["negative_count"] == 1 and v["mean_lift"] > 0)
            lifts.append(v["mean_lift"])
        else:
            need(v["negative_count"] == v["mean_lift"] == 0)
    # One negative cell in each of two views. Neither is an operand in any contrast.
    need(a["min_raw_loss"] == -N*max(lifts) >= -math.log1p(a["max_mass_error"])-1e-14
         and a["max_mean_lift"] == max(lifts) and a["max_document_mean_lift"] == 64*max(lifts))
    need(a["max_abs_point_change"] == a["replicate_bound"] == 0 and result["agreement"] is True)
    for item, r in zip(a["contrasts"], rows, strict=True):
        need(item["contrast"] == r["contrast"] and item["change"] == item["replicate_bound"] == 0)
        close(item["raw_mean"], r["mean"])
        close(item["clamped_mean"], r["mean"])
    need(result["clipped_loss"] == q["comparison"]["loss"])
    material = lambda i: rows[i]["mean"] >= .01 and rows[i]["simultaneous"][0] > 0
    passed = dict(useful_second_query=material(1),
                single_within_001=rows[1]["simultaneous"][1] < .001,
                meaningful_blend=material(7) and material(10), credit_specific=material(8),
                useful_external_second_read=material(9))
    for checks in (q["comparison"]["checks"], result["clipped_checks"]):
        need(passed == checks and all(type(flag) is bool for flag in checks.values()))
    need({k for k, v in passed.items() if v} == {"single_within_001", "meaningful_blend"}
         and rows[1]["simultaneous"][0] < 0 < rows[1]["simultaneous"][1]
         and all(0 < rows[i]["mean"] < .01 for i in (8, 9)))


def joint_levels(data):
    d, s, x = data[PAIR], data[SCREEN]["screen"], data[CONTEXT]
    w, b = d["work"], d["pairs"]
    need(w["step"] == s["step"] == b["step"] == 25344 and w["positions_per_reader"] == 25344*393216)
    inp = s["inference"]
    need((inp["documents"], inp["targets_per_document"], inp["draws"], inp["seed"]) ==
         (64, 256, 20000, 177313) and "One training seed" in inp["scope"])
    need((b["documents"], b["targets"], b["draws"], b["seed"]) == (64, N, 20000, 177313))
    need(set(s["arms"]) == set(d["gpu_minus_cpu_parent"]) == set(w["costs"]) == set(ARMS)
         and set(s["domains"]) == set(DOMAINS) and set(b["readers"]) == set(ARMS+REFS))
    for key, r in b["readers"].items():
        need(set(r["domains"]) == set(DOMAINS) and count(r["hits"]) == r["hit_rate"]*N)
        total = 0
        for g, v in r["domains"].items():
            total += count(v["hits"], N//4)
            need(v["hits"] == v["hit_rate"]*(N//4) and number(v["nll"]) >= 0)
            if key in ARMS:
                cell = s["domains"][g][key]
                close(v["nll"], cell["final"])
                close(v["hit_rate"], cell["final_top"])
            else:
                cell = x["domains"][key][g.lower()]
                close(v["nll"], cell["nll"])
                need(v["hits"] == cell["correct"])
        need(total == r["hits"])
        close(r["nll"], math.fsum(v["nll"] for v in r["domains"].values())/4)
        if key in ARMS:
            arm = s["arms"][key]
            close(r["nll"], arm["final"])
            close(r["hit_rate"], arm["final_top"])
            cost = w["costs"][key]
            need(cost["count"] == 128 and cost["end_step"] == 25344 and
                 0 <= cost["max_normalization_error"] <= 5e-6)
            # The screen records final minus initial native levels in both metrics.
            start, = [v for v in s["corrections"] if (v["arm"], v["contrast"]) ==
                    (key, "native_since_start")]
            drift = d["gpu_minus_cpu_parent"][key]
            need(drift == d["gpu_minus_cpu_parent"]["plain"])
            close(arm["native"]-start["loss"]["mean"]-x["results"]["nll"]["native"],
                  drift["loss"]["mean"])
            close(100*(arm["native_top"]-x["results"]["accuracy"]["native"])
                  -start["accuracy_pp"]["mean"], drift["accuracy_pp"]["mean"])
            for v in drift.values():
                need(abs(v["mean"]) <= v["mean_absolute"] <= v["maximum_absolute"])
        else:
            close(r["nll"], x["results"]["nll"][key])
            close(r["hit_rate"], x["results"]["accuracy"][key])


def joint_effects(data):
    b = data[PAIR]["pairs"]
    need(set(b["families"]) == {"loss", "accuracy_pp"})
    need([(v["arm"], v["reference"]) for v in b["pairs"]] == list(product(ARMS, REFS)))
    for p in b["pairs"]:
        trained, frozen = (b["readers"][p[k]] for k in ("arm", "reference"))
        for k, family in b["families"].items():
            need(family["size"] == 12)
            row = p[k]
            band(row, family["critical"])
            hit = k == "accuracy_pp"
            def contrast(t, f):
                return 100*(t["hit_rate"]-f["hit_rate"]) if hit else f["nll"]-t["nll"]
            close(row["mean"], contrast(trained, frozen))
            means(row)
            need(set(row["domain_signs"]) == set(DOMAINS))
            tally = dict(positive=0, negative=0, zero=0)
            for g in DOMAINS:
                value = row["domains"][g]
                close(value, contrast(trained["domains"][g], frozen["domains"][g]))
                ds = row["domain_signs"][g]
                signs(ds["positive"], ds["zero"], ds["negative"], 16, value, 100 if hit else 0)
                for name in tally:
                    tally[name] += ds[name]
            need(tally == row["signs"])
            if p["reference"] == "contextual":
                if hit:
                    need(row["simultaneous"][0] > 0)
                else:
                    need(row["mean"] < 0 and
                         ((row["simultaneous"][1] < 0) == (p["arm"] in ("plain", "confidence"))))


def _validate(data):
    align(data)
    levels = query_levels(data)
    rows = query_effects(data, levels, "loss")
    hits = query_effects(data, levels, "hit")
    need(hits[1]["mean"] > 0 and hits[1]["simultaneous"][0] < 0 < hits[1]["simultaneous"][1])
    query_precision(data[QUERY], levels, rows)
    joint_levels(data)
    joint_effects(data)
    contextual = data[PAIR]["pairs"]["readers"]["contextual"]
    close(levels["intact", "contextual"]["loss"]["mean"], contextual["nll"])
    need(levels["intact", "contextual"]["correct"] == contextual["hits"])


def validate(data):
    try:
        _validate(data)
    except (KeyError, TypeError, IndexError, AttributeError, OverflowError) as exc:
        raise ValueError("Malformed reader comparison") from exc


def interval(row, digits, scale=1):
    a, b = row["simultaneous"]
    return rf"\([{a*scale:.{digits}f},{b*scale:.{digits}f}]\)"


def sci(value):
    mantissa, e = f"{value:.2e}".split("e")
    return rf"\({mantissa}\times10^{{{int(e)}}}\)"


def render(data):
    validate(data)
    q, d = data[QUERY], data[PAIR]
    c, a, b = q["comparison"], q["precision"]["audit"], d["pairs"]
    loss, hit = c["loss"]["effects"], c["hit"]["effects"][1]
    levels = {(r["mode"], r["path"]):r for r in c["levels"]}
    negative = [-N*r["mean_lift"] for r in a["views"] if r["negative_count"]]
    anchor = b["readers"]["contextual"]
    drift = d["gpu_minus_cpu_parent"]["plain"]
    rows = []
    for pair in b["pairs"]:
        if pair["reference"] != "contextual":
            continue
        key = pair["arm"]
        result = b["readers"][key]
        def cell(metric, digits):
            item = pair[metric]
            return rf"\({item['mean']:+.{digits}f}\) " + interval(item, digits)
        rows.append(f"{key.title()} & {result['nll']:.5f} & {result['hits']:,} & "
                    f"{cell('loss', 5)} & {cell('accuracy_pp', 3)}"+r" \\")
    fields = dict(
        SINGLE=f"{levels['single', CF]['correct']:,}", INTACT=f"{levels['intact', CF]['correct']:,}",
        PP=f"{100*hit['mean']:.3f}", PPBAND=interval(hit, 3, 100),
        NEG1=sci(negative[0]), NEG2=sci(negative[1]), MASS=sci(a["max_mass_error"]),
        EXTRA=f"{d['work']['positions_per_reader']:,}", BASE=f"{anchor['nll']:.5f}",
        HITS=f"{anchor['hits']:,}", ROWS="\n".join(rows),
        DRIFT=f"{drift['loss']['mean']:+.6f}", DRIFT_PP=f"{drift['accuracy_pp']['mean']:+.3f}",
    )
    for name, i in (("D", 1), ("CTX", 7), ("ALONE", 10), ("READ", 9), ("PLAIN", 8)):
        digits = 6 if name == "D" else 5
        fields[name] = rf"\({loss[i]['mean']:.{digits}f}\)"
        fields[name+"BAND"] = interval(loss[i], digits)
    text = TEMPLATE.read_text()
    for key, value in fields.items():
        marker = "@"+key+"@"
        need(text.count(marker) == 1)
        text = text.replace(marker, value)
    need("@" not in text.replace("@{}", ""))
    return text


def verify():
    need(TEX.read_bytes() == render(load()).encode())


if __name__ == "__main__":
    print(render(load()), end="")
