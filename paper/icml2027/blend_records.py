"""Reconcile the frozen-decoder blend from public summaries, without token traces."""

from hashlib import sha256
import json
import math

from cycle_four_records import BASE, ROOT, need

TEX = ROOT / "results/blend.tex"
TEMPLATE = ROOT / "blend_template.tex"
CONTEXT = "context_trial/result.json"
HEADS, CHOICE, PRIMARY, FIXED, GREEDY, PLAN, NOTES = (
    "mixture_transfer/" + name for name in (
        "mix-heads.json", "mix-choice.json", "mix-primary.json", "mix-fixed-primary.json",
        "mix-dense-primary.json", "MIXTURE_CHECK.md", "README.md",
    )
)
SOURCES = {
    HEADS: "edee89dad2d4765718821fb4d19e912b520d2dd0bcea37ddd0ca70cb17885bca",
    CHOICE: "d4a3c48e811deecaeb69c32b83500197413d8010f9e7122b053988e351603de3",
    PRIMARY: "c2dc21a4d7e56a54bc4a93199d9858bdc3db6a87a83f8d78b4b070650cbc7a34",
    FIXED: "49691df3d91eb8274f6dc8807047fbbb209621fbde7da1cd12daf63269c076fc",
    GREEDY: "43ff40cf450dd8d9603294323f6f840251a726a1fb505b9336ebeb60eef1708b",
    PLAN: "937e17efc6586ee2bec3e542330bbbebe40df468aa7f1d782350920044923405",
    NOTES: "7d475a21ad678ed2ba8d9a05b0054b41799529aee1bc2e1532a984526d9bac55",
}
CONTEXT_PIN = "b0af748d8fc1810f57c0b4226846b5a7bcc7c033a35962b986200dfa7703d55e"
SHARED = {CONTEXT}
DOMAINS = ("english", "chinese", "math", "qa")
ARMS = ("plain", "confidence", "follow", "credit")
EXITS = [h + "." + r for h in ARMS for r in ("initial", "final")]
BASELINES = {"contextual", "native", "edit", "complete", "cache", "shared", "context_alternative"}
ARM = "credit.final"
PICK = ARM + ".constant2"
ALONE = ARM + ".sparse"
PLAIN = "plain.final"
N = 64 * 256
ROWS = (("Contextual", "contextual"), ("Credit alone", ALONE),
        ("Plain blend, read 1", "plain.initial"), ("Plain blend, read 2", PLAIN),
        ("Credit blend, read 1", "credit.initial"), ("Credit blend, read 2", ARM))


def load():
    records = {}
    for name, pin in (SOURCES | {CONTEXT: CONTEXT_PIN}).items():
        raw = (BASE / name).read_bytes()
        need(sha256(raw).hexdigest() == pin)
        records[name] = json.loads(raw) if name.endswith(".json") else raw.decode()
    return records


def close(x, y, tol=2e-12):
    need(type(x) in (int, float) and math.isfinite(x) and abs(x - y) <= tol)


def selection(c, p):
    """Independently enumerate head, exit and rule, then freeze the training choice."""
    val = c["validation"]
    constant = [f"constant{i}" for i in range(1, 8)]
    adaptive = [k + str(i) for k in ("all", "copy", "native") for i in range(3)]
    rules = {"contextual"} | {r + "." + k for r in EXITS for k in ["sparse", *constant, *adaptive]}
    need(c["n"] == 48 * 512 and set(val) == rules and len(val) == 137)
    need(all(math.isfinite(x) and x > 0 for x in val.values()))
    need(min(val, key=val.get) == c["policy"]["candidate"] == p["chosen"] == PICK)
    need(c["policy"]["reader"] == ARM and c["policy"]["constant"] == PICK)
    curves = [(r, val) for r in EXITS] + [(ARM, p["means"])]
    for name, values in curves:
        # Mean negative log likelihood is convex in the probability fraction.
        grid = [values["contextual"]] + [values[name + "." + k] for k in constant + ["sparse"]]
        need(all(a + c >= 2 * b - 1e-12 for a, b, c in zip(grid, grid[1:], grid[2:])))
    pairs = c["comparisons"]
    need(len(c["controls"]) == len(p["means"]) == 28 and set(c["controls"]) == set(p["means"]))
    need(len(pairs) == 39 and all(k == a + " vs " + b and a != b
                                 and {a, b} <= p["means"].keys() for k, (a, b) in pairs.items()))
    need({b for a, b in pairs.values() if a == PICK} == set(p["means"]) - {PICK})
    return {tuple(pair) for pair in pairs.values()}


def family(rows, pairs, levels, anchor, context, accuracy=False):
    """Recover domain levels from contrasts to a common anchor and check all cycles."""
    need(set(rows) == {a + " vs " + b for a, b in pairs})
    sign = 1 if accuracy else -1
    dom = {anchor: [0.] * 4}
    for b in levels.keys() - {anchor}:
        x = rows[anchor + " vs " + b]["domains"]
        need(set(x) == set("0123"))
        dom[b] = [-sign * x[str(i)] for i in range(4)]

    def level(method, language):
        item = context["domains"][method][language]
        return item["correct"] / (N // 4) if accuracy else item["nll"]

    for method in BASELINES:
        for i, language in enumerate(DOMAINS):
            close(dom[method][i] - dom["contextual"][i],
                  level(method, language) - level("contextual", language))
    holm = 0.
    for i, key in enumerate(sorted(rows, key=lambda k: rows[k]["p"])):
        a, b = key.split(" vs ")
        r = rows[key]
        close(r["mean"], sign * (levels[a] - levels[b]))
        need(set(r["domains"]) == set("0123"))
        for j, (x, y) in enumerate(zip(dom[a], dom[b])):
            close(r["domains"][str(j)], sign * (x - y))
        close(r["mean"], math.fsum(r["domains"].values()) / 4)
        counts = [r[k] for k in ("wins", "losses", "ties")]
        need(all(type(t) is int and t >= 0 for t in counts) and sum(counts) == 64)
        # Pointwise limits and raw sign probabilities are supplied, not regenerated.
        lo, hi = r["ci95"]
        best = 64 * r["mean"] - 63 * r["without_best"]
        need(math.isfinite(lo) and math.isfinite(hi) and lo <= r["mean"] <= hi
             and math.isfinite(best) and best + 1e-11 >= max(hi, *r["domains"].values()))
        if accuracy:
            close(best * 256, round(best * 256), 1e-10)
            need(-1 <= lo <= hi <= 1 and -1 <= best <= 1)
            for rate in r["domains"].values():
                close(rate * (N // 4), round(rate * (N // 4)))
        raw = r["p"]
        need(0 < raw <= 1 and raw == round(raw * 100001) / 100001)
        holm = min(1., max(holm, raw * (len(rows) - i)))
        close(r["holm"], holm)
        adjusted = min(1., 2 * holm)
        close(r["adjusted"], adjusted)
        need(r["meets"] is (lo > 0 and adjusted < .05 and (accuracy or r["mean"] >= .01)))


def validate(d):
    h, c, p, f, g, ctx = (d[k] for k in (HEADS, CHOICE, PRIMARY, FIXED, GREEDY, CONTEXT))
    need("earlier F2 decoder at step 8,834" in d[NOTES] and "learning-rate" in d[NOTES]
         and "four step 4,096 heads" in d[PLAN] and "172 remaining" in d[PLAN])
    need(set(h["heads"]) == set(ARMS) and h["params"] == 46338)
    need(sha256(json.dumps(h, separators=(",", ":")).encode()).hexdigest() == c["identity"]
         == SOURCES[HEADS] and c["id"] == p["id"] and p["selection"] == SOURCES[CHOICE])
    need(p["group"] == "primary" and p["reference"] == ctx["archive"] and ctx["seed"] == 42
         and ctx["target_hash"] == "b3f2dfcceaaa136553b8755f9e5b7d0d74e98ad469f3908dede69779f44db772"
         and ctx["step"] == 11778 and ctx["split"] == "development"
         and ctx["checkpoint"] == "1b8ba7e38e901de706ecb6e195def900448269bbdb3c4d4db685cbd8920559a5")
    need(f["inputs"] == SOURCES[PRIMARY] and f["protocol"] == SOURCES[PLAN] and g["reader"] == ARM
         and g["id"] == "245390982bb0973a6f0fe7d440c9c97e18e8147ee1db6a4dace2ba7f2e1ccfeb"
         and g["source"] == "f77a2c9ab106e3802ed681dee7fcb5828010799d2215c5264b589e049fdf8c5c")
    ref = ctx["results"]
    need(ref["domain_counts"] == [16] * 4 and ref["choice"] == "contextual"
         and ref["documents"] == p["histories"] == f["n"] == g["documents"] == 64
         and ref["positions"] == p["targets"] == N)
    family(p["comparisons"], selection(c, p), p["means"], PICK, ctx)
    means, records = f["means"], g["records"]
    need(set(means) == set(records) == BASELINES | set(EXITS) | {ALONE})
    pairs = {(ARM, k) for k in means if k != ARM} | {(a + ".final", a + ".initial") for a in ARMS}
    for k, score in records.items():
        need(type(score["right"]) is int and 0 <= score["right"] <= N and score["nll"] >= 0)
        close(score["accuracy"], score["right"] / N)
        close(score["nll"], means[k], 5e-10)
        if k in BASELINES:
            native = ctx["domains"][k]
            close(ref["nll"][k], math.fsum(v["nll"] for v in native.values()) / 4)
            close(ref["nll"][k], means[k])
            close(ref["accuracy"][k], score["accuracy"])
            need(sum(v["correct"] for v in native.values()) == score["right"])
    family(f["loss"], pairs, means, ARM, ctx)
    for metric in ("loss", "accuracy"):
        field = "nll" if metric == "loss" else "accuracy"
        scores = {k: v[field] for k, v in records.items()}
        family(g[metric], pairs, scores, ARM, ctx, metric == "accuracy")
    close(means[ARM], p["means"][PICK])
    for k in BASELINES | {ALONE}:
        close(means[k], p["means"][k])
        before = p["comparisons"][PICK + " vs " + k]
        after = f["loss"][ARM + " vs " + k]
        need(all(before[x] == after[x] for x in before.keys() - {"holm", "adjusted"}))
    need(set(g["errors"]) == set(f["loss"]))
    for key, r in f["loss"].items():
        a, b = key.split(" vs ")
        dense, error = g["loss"][key], g["errors"][key]
        for i in range(2):
            close(dense["ci95"][i], r["ci95"][i], 5e-10)
        for i in "0123":
            close(dense["domains"][i], r["domains"][i], 2e-9)
        need(all(dense[k] == r[k] for k in ("wins", "losses", "ties", "p", "meets")))
        gained, lost = error["rescued"], error["lost"]
        common = records[a]["right"] - gained
        need(type(gained) is int and type(lost) is int and min(gained, lost) >= 0
             and common == records[b]["right"] - lost and 0 <= common <= N - gained - lost)
    need(p["comparisons"][PICK + " vs contextual"]["meets"]
         and g["accuracy"][ARM + " vs contextual"]["meets"]
         and 0 < means[PLAIN] - means[ARM] < .01
         and g["accuracy"][ARM + " vs " + PLAIN]["adjusted"] >= .05)


def render(d):
    validate(d)
    p, f, g = d[PRIMARY], d[FIXED], d[GREEDY]
    gain = p["comparisons"][PICK + " vs contextual"]
    relative = f["loss"][ARM + " vs " + PLAIN]
    hits = g["accuracy"][ARM + " vs contextual"]
    errors = g["errors"][ARM + " vs contextual"]
    plain = g["accuracy"][ARM + " vs " + PLAIN]
    rows = []
    for title, key in ROWS:
        score = g["records"][key]
        rows.append(f"{title} & {f['means'][key]:.6f} & {score['right']:,} & "
                    f"{100 * score['accuracy']:.3f}" + r" \\")

    def interval(row, scale=1, digits=6):
        lo, hi = row["ci95"]
        return rf"\([{lo * scale:.{digits}f},{hi * scale:.{digits}f}]\)"

    replacements = {
        "ROWS": "\n".join(rows),
        "GAIN": f"{gain['mean']:.6f}", "BAND": interval(gain), "WINS": str(gain["wins"]),
        "FIXED": str(errors["rescued"]), "LOST": str(errors["lost"]),
        "POINTS": f"{100 * hits['mean']:.3f}", "POINT_BAND": interval(hits, 100, 3),
        "SHARE": f"{100 * (1 - relative['mean'] / gain['mean']):.1f}",
        "EXTRA": f"{relative['mean']:.6f}", "EXTRA_BAND": interval(relative),
        "HITS": str(round(N * plain["mean"])), "P": f"{plain['adjusted']:.3f}",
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
