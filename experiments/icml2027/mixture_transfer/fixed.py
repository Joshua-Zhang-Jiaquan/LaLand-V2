"""Audit the common F2 forecasts at 75% contextual and 25% transferred weight.

The paired bootstrap limits and unadjusted probabilities are supplied. No
document vectors are used here. Family membership follows MIXTURE_CHECK.md.
"""

from hashlib import sha256
import math
from statistics import mean

from . import audit
from .audit import (ARM, HERE, PRIMARY, CHOSEN, DOMAINS, close, combine, mix_choice,
                    read, require)

CHECK = "937e17efc6586ee2bec3e542330bbbebe40df468aa7f1d782350920044923405"
FIXED = "49691df3d91eb8274f6dc8807047fbbb209621fbde7da1cd12daf63269c076fc"
REFERENCES = (*mix_choice.EARLY, ARM + ".sparse")
FORECASTS = (*REFERENCES, *combine.READS)
PAIRS = (tuple((ARM, b) for b in FORECASTS if b != ARM)
         + tuple((a + ".final", a + ".initial") for a in combine.ARMS if a != "credit"))
TESTS = {a + " vs " + b: (a, b) for a, b in PAIRS}


def entries():
    require(sha256((HERE / "MIXTURE_CHECK.md").read_bytes()).hexdigest() == CHECK,
            "different follow-up protocol")
    _, scores, tests = audit.reconcile(*audit.records())
    return read("mix-fixed-primary.json", FIXED), scores, tests


def validate_tests(rows, means, count):
    require(set(rows) == set(TESTS) and len(rows) == 18 and set(means) == set(FORECASTS)
            and len(means) == 16 and all(math.isfinite(v) and v >= 0 for v in means.values()),
            "missing or invalid forecast")
    adjusted = 0.
    for j, k in enumerate(sorted(rows, key=lambda key: rows[key]["p"])):
        a, b = TESTS[k]
        x = rows[k]
        require(set(x) == {"mean", "ci95", "p", "holm", "adjusted", "wins", "ties",
                           "losses", "without_best", "domains", "meets"}, "invalid schema")
        close(means[b] - means[a], x["mean"])
        require(set(x["domains"]) == set("0123") and len(x["ci95"]) == 2
                and all(map(math.isfinite, x["ci95"])) and x["ci95"][0] <= x["ci95"][1],
                "invalid interval or domain set")
        close(mean(x["domains"].values()), x["mean"])
        n = [x[field] for field in ("wins", "ties", "losses")]
        require(all(type(v) is int and v >= 0 for v in n) and sum(n) == count
                and math.isfinite(x["without_best"])
                and x["without_best"] <= x["mean"] + 1e-12, "invalid paired counts")
        # Each domain has the same number of documents. The best document
        # must be at least as good as every domain average.
        best = count * x["mean"] - (count - 1) * x["without_best"]
        require(best + 1e-11 >= max(x["domains"].values()), "impossible removal")
        require(0. < x["p"] <= 1., "invalid probability")
        close(x["p"] * 100001, round(x["p"] * 100001))
        adjusted = min(1., max(adjusted, x["p"] * (len(rows) - j)))
        close(x["holm"], adjusted)
        close(x["adjusted"], min(1., adjusted * 2.))
        require(x["meets"] is (x["mean"] >= .01 and x["ci95"][0] > 0.
                               and x["adjusted"] < .05), "incorrect effect decision")
    # The four first-to-final shifts can be reconstructed from the comparisons
    # with Credit final, even within each domain. Neither CI nor p is additive.
    for a in combine.ARMS[:-1]:
        early = rows[ARM + " vs " + a + ".initial"]["domains"]
        late = rows[ARM + " vs " + a + ".final"]["domains"]
        effect = rows[a + ".final vs " + a + ".initial"]["domains"]
        for d in early:
            close(early[d] - late[d], effect[d])


def verify(report, earlier, previous):
    require(report["protocol"] == CHECK and report["inputs"] == PRIMARY and report["n"] == 64,
            "wrong panel or protocol")
    scores, tests = report["means"], report["loss"]
    validate_tests(tests, scores, 64)
    close(scores[ARM], earlier[CHOSEN])
    for b in REFERENCES:
        close(scores[b], earlier[b])
        left = tests[ARM + " vs " + b]
        old = previous[CHOSEN + " vs " + b]
        # The multiplicities of the two families differ. Compare all underlying
        # unadjusted evidence without transplanting the adjusted probabilities.
        for name in ("mean", "ci95", "p", "wins", "losses", "ties", "without_best", "domains"):
            require(left[name] == old[name], "changed earlier comparison")
    return scores, tests


def decompose(scores):
    """Two paths from the same starting forecast to the same final blend."""
    full = scores["contextual"] - scores[ARM]
    paths = {}
    for alt in ("plain.final", "credit.initial"):
        common = scores["contextual"] - scores[alt]
        extra = scores[alt] - scores[ARM]
        close(common + extra, full)
        paths[alt] = (common, extra, None if full == 0. else common / full)
    return paths


def render():
    scores, tests = verify(*entries())
    lines = ["# Which part of the gain depends on Credit?", "",
             "Each blend keeps 75% of the same contextual prediction. All four heads "
             "use the same F2 step 11,778 states. Loss is in nats per accepted token. "
             "Each forecast scores the same 16,384 targets.", "",
             "| Step 4,096 head | First read | Second read | Gain from second | "
             "Pointwise 95% | Adjusted p |", "|---|---:|---:|---:|---:|---:|"]
    for arm in combine.ARMS:
        early, late = arm + ".initial", arm + ".final"
        x = tests[late + " vs " + early]
        lo, hi = x["ci95"]
        lines.append(f"| {arm.title()} | {scores[early]:.6f} | {scores[late]:.6f} | "
                     f"{x['mean']:.6f} | [{lo:.6f}, {hi:.6f}] | {x['adjusted']:.6f} |")
    lines += ["", "## Two ways to break down the same gain", "",
              "Each row accounts for the full improvement over contextual. "
              "The rows overlap. Shares are ratios of sample means.", "",
              "| Intermediate blend | Gain already present | Additional gain to Credit final | "
              "Share already present |", "|---|---:|---:|---:|"]
    for alt, (a, b, f) in decompose(scores).items():
        lines.append(f"| {alt} | {a:.6f} | {b:.6f} | {f:.1%} |")
    lines += ["", "## All 18 paired loss comparisons", "",
              "Positive gains favor the left side. Intervals use paired, domain-stratified "
              "document resampling. Adjusted probabilities use Holm within these 18 tests "
              "and a factor of two for the planned groups. Passing requires a gain of at "
              "least 0.01 nats, a positive lower limit and an adjusted p below 0.05.", "",
              "| Left | Right | Gain | Pointwise 95% | Adjusted p | Wins / ties / losses | "
              "Omit best | Pass |", "|---|---|---:|---:|---:|---:|---:|---|"]
    for k, (a, b) in TESTS.items():
        x = tests[k]
        lo, hi = x["ci95"]
        lines.append(f"| {a} | {b} | {x['mean']:.6f} | [{lo:.6f}, {hi:.6f}] | "
                     f"{x['adjusted']:.6f} | {x['wins']} / {x['ties']} / {x['losses']} | "
                     f"{x['without_best']:.6f} | {'Yes' if x['meets'] else 'No'} |")
    lines += ["", "## Domain gains", "",
              "Each domain mean covers 16 documents. Keep all four, regardless of sign.", "",
              "| Left | Right | " + " | ".join(DOMAINS) + " |", "|---|---|---:|---:|---:|---:|"]
    for k, (a, b) in TESTS.items():
        lines.append("| " + a + " | " + b + " | " + " | ".join(
            f"{tests[k]['domains'][str(i)]:.6f}" for i in range(4)) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    print(render(), end="")
