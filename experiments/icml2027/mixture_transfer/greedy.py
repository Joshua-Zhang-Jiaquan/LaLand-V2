"""Verify the public matched greedy and likelihood aggregates with the standard library."""

from hashlib import sha256
import json
import math
from pathlib import Path
from typing import NamedTuple


HERE = Path(__file__).resolve().parent
DENSE = "43ff40cf450dd8d9603294323f6f840251a726a1fb505b9336ebeb60eef1708b"
FIXED = "49691df3d91eb8274f6dc8807047fbbb209621fbde7da1cd12daf63269c076fc"
CHECK = "937e17efc6586ee2bec3e542330bbbebe40df468aa7f1d782350920044923405"
MANIFEST = "e7f8a7eb7dc8d9d139c15f51ace2428e6f05baa945065c010fb764113f3c6add"
PRIMARY = "c2dc21a4d7e56a54bc4a93199d9858bdc3db6a87a83f8d78b4b070650cbc7a34"
STUDY = "245390982bb0973a6f0fe7d440c9c97e18e8147ee1db6a4dace2ba7f2e1ccfeb"
SOURCE = "f77a2c9ab106e3802ed681dee7fcb5828010799d2215c5264b589e049fdf8c5c"

DOCS, WIDTH = 64, 256
N = DOCS * WIDTH
DOMAINS = ("0", "1", "2", "3")
ARM = "credit.final"
HEADS = ("plain", "confidence", "follow", "credit")
READS = tuple(f"{head}.{stage}" for head in HEADS for stage in ("initial", "final"))
FORECASTS = ("native", "edit", "complete", "cache", "shared", "context_alternative",
             "contextual", "credit.final.sparse", *READS)
PAIRS = (tuple((ARM, b) for b in FORECASTS if b != ARM)
         + tuple((h + ".final", h + ".initial") for h in HEADS[:-1]))
TESTS = {a + " vs " + b: (a, b) for a, b in PAIRS}


class Panel(NamedTuple):
    documents: int
    study: str
    source: str
    inputs: str


FIRST = Panel(DOCS, STUDY, SOURCE, PRIMARY)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def keys(data, names):
    require(type(data) is dict and set(data) == set(names), "wrong aggregate fields or coverage")


def number(x):
    require(type(x) in (int, float) and math.isfinite(x), "expected a finite number")
    return x


def count(x, upper):
    require(type(x) is int and 0 <= x <= upper, "invalid count")
    return x


def close(x, y, tolerance=1e-12):
    require(abs(number(x) - number(y)) <= tolerance, "aggregate disagreement")


def pinned(name, digest):
    raw = (HERE / name).read_bytes()
    require(sha256(raw).hexdigest() == digest, "changed input " + name)
    return raw


def entries():
    """Read only the pinned public records and protocol from this directory."""
    pinned("MIXTURE_CHECK.md", CHECK)
    return (json.loads(pinned("mix-dense-primary.json", DENSE)),
            json.loads(pinned("mix-fixed-primary.json", FIXED)))


def records(report, fixed, panel=FIRST):
    total = panel.documents * WIDTH
    keys(report, ("id", "source", "reader", "documents", "records", "accuracy",
                  "loss", "errors", "mean_seconds", "maximum"))
    require(report["id"] == panel.study and report["source"] == panel.source and report["reader"] == ARM
            and count(report["documents"], panel.documents) == panel.documents, "different source or panel")
    keys(fixed, ("protocol", "inputs", "n", "means", "loss"))
    require(fixed["protocol"] == CHECK and fixed["inputs"] == panel.inputs
            and count(fixed["n"], panel.documents) == panel.documents, "different fixed comparison")
    keys(fixed["means"], FORECASTS)
    keys(fixed["loss"], TESTS)
    times = report["mean_seconds"]
    require(type(times) is list and len(times) == 4 and all(number(t) >= 0 for t in times),
            "invalid phase timings")
    scores = report["records"]
    keys(scores, FORECASTS)
    for key, rec in scores.items():
        keys(rec, ("right", "accuracy", "nll"))
        hits = count(rec["right"], total)
        require(number(rec["accuracy"]) == hits / total, "incorrect hit fraction")
        # A wrong argmax leaves at most half of the probability on the target.
        require(number(rec["nll"]) >= (1 - hits / total) * math.log(2), "impossible NLL")
    gap = max(abs(v["nll"] - number(fixed["means"][k])) for k, v in scores.items())
    require(gap <= 4.2e-10 and gap <= number(report["maximum"]) <= 1.5e-5,
            "inconsistent dense reconstruction")
    return scores


def pair_counts(rows, scores, errors, documents=DOCS):
    """Check the four cells of each paired correctness table and the document totals."""
    total = documents * WIDTH
    keys(errors, TESTS)
    shared = {}
    for key, (a, b) in TESTS.items():
        changes = errors[key]
        keys(changes, ("rescued", "lost"))
        rescued, lost = (count(changes[k], total) for k in ("rescued", "lost"))
        common = scores[a]["right"] - rescued
        require(common == scores[b]["right"] - lost and 0 <= common <= total - rescued - lost,
                "impossible correction table")
        shared[a, b] = common

        row = rows[key]
        wins, defeats = row["wins"], row["losses"]
        net = rescued - lost
        require(row["mean"] == net / total, "inconsistent gain")
        removed = net - row["without_best"] * (documents - 1) * WIDTH
        best = round(removed)
        close(removed, best, 1e-10)
        require(-WIDTH <= best <= WIDTH and (best > 0) == (wins > 0)
                and (wins > 0 or (best == 0) == (row["ties"] > 0)), "invalid best history")
        require(rescued >= wins + max(best - 1, 0) and lost >= defeats
                and net <= wins * best - defeats, "infeasible document counts")

        # The 43-history domain mean need not have an exact binary representation.
        shares = row["domains"].values()
        changes_by_domain = [round(v * (total // 4)) for v in shares]
        require(all(v == x / (total // 4)
                    for v, x in zip(shares, changes_by_domain, strict=True))
                and sum(changes_by_domain) == net
                and all(abs(x) <= total // 4 for x in changes_by_domain)
                and sum(max(x, 0) for x in changes_by_domain) <= rescued
                and sum(max(-x, 0) for x in changes_by_domain) <= lost, "invalid domain counts")
        min_wins = sum(math.ceil(x / max(best, 1)) for x in changes_by_domain if x > 0)
        min_losses = sum(math.ceil(-x / WIDTH) for x in changes_by_domain if x < 0)
        require(min_wins <= wins and min_losses <= defeats, "impossible domain sign counts")
        # With 20,000 draws the linear 2.5% and 97.5% quantiles interpolate
        # adjacent integer totals at multiples of 1/40 of a hit.
        for q in row["ci95"]:
            require(-1 <= q <= 1, "invalid accuracy interval")
            close(q * total * 40, round(q * total * 40), 1e-7)

    # Each triple shares the same positions. An integer all-correct count must
    # exist that makes all eight cells of its joint correctness table nonnegative.
    for a, b in PAIRS[-3:]:
        ca, cb, ab = shared[ARM, a], shared[ARM, b], shared[a, b]
        w, x, y = (scores[k]["right"] for k in (ARM, a, b))
        lower = max(0, ca + cb - w, ca + ab - x, cb + ab - y)
        upper = min(ca, cb, ab, total - w - x - y + ca + cb + ab)
        require(lower <= upper, "incompatible overlapping corrections")


def row_fields(row, documents=DOCS):
    keys(row, ("mean", "ci95", "p", "holm", "adjusted", "wins", "losses",
               "ties", "without_best", "domains", "meets"))
    keys(row["domains"], DOMAINS)
    values = [number(v) for v in row["domains"].values()]
    close(math.fsum(values) / 4, row["mean"])
    require(sum(count(row[k], documents) for k in ("wins", "losses", "ties")) == documents,
            "wrong number of documents")
    ci = row["ci95"]
    require(type(ci) is list and len(ci) == 2 and number(ci[0]) <= number(ci[1]),
            "invalid interval")
    best = documents * row["mean"] - (documents - 1) * number(row["without_best"])
    require(best + 1e-11 >= max(*values, ci[1]), "impossible omission of best history")
    p = number(row["p"])
    numerator = round(p * 100001)
    require(1 <= numerator <= 100001 and p == numerator / 100001,
            "wrong sign-flip probability grid")


def family(rows, scores, metric, documents=DOCS):
    keys(rows, TESTS)
    for key, (a, b) in TESTS.items():
        row = rows[key]
        row_fields(row, documents)
        if metric == "accuracy":
            close(row["mean"], scores[a]["accuracy"] - scores[b]["accuracy"])
        else:
            close(row["mean"], scores[b]["nll"] - scores[a]["nll"])
    running = 0.
    for i, key in enumerate(sorted(rows, key=lambda k: rows[k]["p"])):
        row = rows[key]
        running = min(1., max(running, (len(rows) - i) * row["p"]))
        adjusted = min(1., 2 * running)
        close(row["holm"], running, 1e-15)
        close(row["adjusted"], adjusted, 1e-15)
        floor = 0. if metric == "accuracy" else .01
        require(row["meets"] is (row["mean"] >= floor and row["ci95"][0] > 0
                                  and adjusted < .05), "incorrect effect decision")
    for a, b in PAIRS[-3:]:
        for d in DOMAINS:
            first = rows[ARM + " vs " + b]["domains"][d]
            second = rows[ARM + " vs " + a]["domains"][d]
            close(first - second, rows[a + " vs " + b]["domains"][d])


def verify(report, fixed, panel=FIRST):
    """Check aggregate consistency without reconstructing the private predictions."""
    scores = records(report, fixed, panel)
    for metric in ("loss", "accuracy"):
        family(report[metric], scores, metric, panel.documents)
    pair_counts(report["accuracy"], scores, report["errors"], panel.documents)
    # The independent realized-target calculation differs slightly in floating
    # point. Document signs, test probabilities and decisions must agree exactly.
    for key, row in report["loss"].items():
        old = fixed["loss"][key]
        row_fields(old, panel.documents)
        for k in ("p", "holm", "adjusted", "wins", "losses", "ties", "meets"):
            require(row[k] == old[k] and type(row[k]) is type(old[k]),
                    "changed fixed-weight comparison")
        for k in ("mean", "without_best"):
            close(row[k], old[k], 2e-9)
        for d in DOMAINS:
            close(row["domains"][d], old["domains"][d], 2e-9)
        for x, y in zip(row["ci95"], old["ci95"], strict=True):
            close(x, y, 2e-9)
    return report


def render():
    """Reproduce the short primary-panel report from the checked public aggregates."""
    data, fixed = entries()
    report = verify(data, fixed)
    scores, acc, loss = (report[k] for k in ("records", "accuracy", "loss"))
    baseline = ARM + " vs contextual"
    second = ARM + " vs credit.initial"
    changes = report["errors"]
    x, y = acc[baseline], acc[second]
    credit = scores[ARM]
    gap = max(abs(v["nll"] - fixed["means"][k]) for k, v in scores.items())
    domain_gain = x["domains"].values()
    comparisons = sum(v["meets"] for v in acc.values())
    lines = [
        "# Does the fixed blend predict more next tokens correctly?", "",
        f"The selected blend got **{credit['right']:,} of {N:,} right ({credit['accuracy']:.3%})** "
        f"on {DOCS} reused development histories. It corrected {changes[baseline]['rescued']} "
        f"contextual errors and introduced {changes[baseline]['lost']}, a net gain of "
        f"**{credit['right'] - scores['contextual']['right']} correct predictions** "
        f"({100*x['mean']:+.3f} percentage points). "
        f"It improved accuracy on {x['wins']} histories, tied on {x['ties']} and declined on "
        f"{x['losses']}. Omitting its strongest history leaves {100*x['without_best']:+.3f} "
        f"percentage points. Domain gains range from {100*min(domain_gain):+.3f} to "
        f"{100*max(domain_gain):+.3f} points.", "",
        "One F2 step 11,778 pass supplies the true prefix to all forecasts. Each blend mixes "
        "75% contextual and 25% transferred probability before choosing the highest-probability "
        "token. The four transferred heads come from step 4,096. The first 15 rows compare "
        "the selected two-read Credit blend with each alternative. The final three compare "
        "two reads with one for the named head.", "",
        "| Alternative or within-head change | Comparator hits | Corrected / lost | "
        "Gain in points | Pointwise 95% | Adjusted p | Pass |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    labels = {"credit.final.sparse": "Credit alone", "complete": "Complete lexical",
              "cache": "Neural cache", "context_alternative": "Alternative contextual"}
    for key, (a, b) in TESTS.items():
        if a != ARM:
            name = a.split(".")[0].title() + " second read"
        elif b in READS:
            name = b.split(".")[0].title() + " blend " + ("×1" if b.endswith("initial") else "×2")
        else:
            name = labels.get(b, b.title())
        z, c = acc[key], changes[key]
        lo, hi = z["ci95"]
        lines.append(f"| {name} | {scores[b]['right']:,} | {c['rescued']:,} / {c['lost']:,} | "
                     f"{100*z['mean']:+.3f} | [{100*lo:.3f}, {100*hi:.3f}] | {z['adjusted']:.6f} | "
                     f"{'Yes' if z['meets'] else 'No'} |")
    lines += [
        "",
        f"The [protocol](MIXTURE_CHECK.md) requires a positive lower limit and adjusted p below "
        f"0.05 for accuracy. Only {comparisons} of 18 comparisons pass. Accuracy remains unresolved against "
        "Credit alone and between the blends. A positive pointwise interval can miss the "
        "multiplicity criterion.", "",
        f"On the same targets the blend scored {credit['nll']:.6f} nats per token, "
        f"compared with {scores['contextual']['nll']:.6f} for contextual alone. "
        f"Credit’s second external read corrected {changes[second]['rescued']} decisions and "
        f"lost {changes[second]['lost']} (adjusted p {y['adjusted']:.6f}). Its [loss gain](FIXED.md) "
        f"of {loss[second]['mean']:.6f} nats falls short of the 0.01-nat materiality threshold. "
        "Assigning more probability to the observed token can leave the winning token unchanged. "
        "These results do not identify the best reader, measure free generation or establish speed. "
        "The other 172 development histories are outside this comparison.", "",
        "## Verification", "",
        "The [aggregate](mix-dense-primary.json) supplies pointwise intervals from resampling documents within domains "
        "and raw sign-flip probabilities. The [verifier](greedy.py) checks coverage, hit accounting, "
        "domain totals and rounding. It recomputes Holm adjustments separately for the 18 accuracy "
        "and 18 loss contrasts, then doubles each for the two planned groups and caps it at one. "
        f"Across 16 mean losses the [fixed-weight calculation](mix-fixed-primary.json) "
        f"has a maximum discrepancy of {gap:.6e} nats. The source reports a maximum target-level discrepancy of "
        f"{report['maximum']:.6e} nats. Public aggregates cannot reconstruct the per-token "
        "predictions, private document resamples or raw tests.", "",
        "SHA-256 digests", "",
        f"- Public aggregate `{DENSE}`",
        f"- Fixed-weight aggregate `{FIXED}`",
        f"- Protocol `{CHECK}`",
        f"- Original METHOD manifest `{MANIFEST}`", "",
        "Run from `experiments/icml2027` with Python 3.10 or newer.", "",
        "~~~bash",
        "python -B -S -m mixture_transfer.greedy | cmp - mixture_transfer/GREEDY.md",
        "python -B -S -m unittest discover -s mixture_transfer/tests -p test_greedy.py",
        "~~~",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    print(render(), end="")
