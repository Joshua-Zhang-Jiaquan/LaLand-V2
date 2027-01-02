"""Verify the second greedy report against the pre-existing fixed-weight comparison."""
from hashlib import sha256
import json

from mixture_transfer import greedy as g

from . import HERE, MORE, PINS, records, validate

PIN = "43ce02b36d29df78ca12590961b9a313675e5e66cf86c8d2251631bbe9d3566d"
GROUP = g.Panel(
    MORE,
    "427428591628d03592ce243fbb6f855f5bf6cba5d45318fe3c514f84dc15d59e",
    "c762844307296d4ef2e514d1e3f635004f85d4c4654b36528b27b15eda7abd7e",
    PINS["mix-rest.json"],
)


def entries():
    raw = (HERE / "mix-dense-rest.json").read_bytes()
    g.require(sha256(raw).hexdigest() == PIN, "different release")
    primary, follow = validate(*records())
    dense, first = g.entries()
    g.require(first == primary, "different earlier panel")
    g.verify(dense, first)
    return json.loads(raw), follow


def verify(report, fixed):
    return g.verify(report, fixed, GROUP)


def render():
    report, follow = entries()
    verify(report, follow)
    scores = report["records"]
    total = GROUP.documents * g.WIDTH
    gap = max(abs(r["nll"] - follow["means"][k]) for k, r in scores.items())
    acc = report["accuracy"]
    def pair(b):
        return g.ARM + " vs " + b
    lead = scores[g.ARM]
    x = acc[pair("contextual")]
    y = report["errors"][pair("contextual")]
    base = scores["contextual"]
    lines = [
        "# Which predictions changed on the remaining 172 histories?", "",
        "[Fixed-weight loss results](README.md) · [Earlier 64](../mixture_transfer/GREEDY.md) · "
        "[Protocol](../mixture_transfer/MIXTURE_CHECK.md) · [Released aggregate](mix-dense-rest.json)", "",
        f"The Credit blend got **{lead['right']:,} of {total:,} right ({lead['accuracy']:.3%})**. "
        f"It corrected {y['rescued']} contextual mistakes and introduced {y['lost']}, "
        f"a gain of {lead['right']-base['right']} next tokens. Accuracy rose on {x['wins']} histories, "
        f"fell on {x['losses']} and tied on {x['ties']}. Removing the strongest win left a "
        f"{100*x['without_best']:.3f} percentage point gain.", "",
        "For each full-vocabulary prediction we use the accepted prefix and the same F2 step 11,778 "
        "outputs. Each blend assigns 75% probability weight to the contextual reader and 25% to "
        "a transferred step 4,096 head before choosing a single token. Each row compares Credit "
        "after two external reads with the named reference, except for the last three within-head "
        "comparisons. Positive differences favor the first reader.", "",
        "| Comparison | Reference hits | Corrected | Lost | Gain in points | Pointwise 95% | Adjusted p | Pass |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    names = {"credit.final.sparse": "Credit alone", "complete": "Complete lexical",
             "context_alternative": "Alternative contextual", "cache": "Neural cache"}
    for k, (a, b) in g.TESTS.items():
        name = names.get(b, b.title())
        if a != g.ARM:
            name = a.split(".")[0].title()+" second vs first"
        elif b in g.READS:
            name = b.split(".")[0].title()+" blend "+("×1" if b.endswith("initial") else "×2")
        row, changes = acc[k], report["errors"][k]
        lo, hi = row["ci95"]
        lines.append(f"| {name} | {scores[b]['right']:,} | {changes['rescued']:,} | {changes['lost']:,} | "
                     f"{100*row['mean']:+.4f} | [{100*lo:+.4f}, {100*hi:+.4f}] | "
                     f"{row['adjusted']:.6f} | {'Yes' if row['meets'] else 'No'} |")
    two = acc[pair("credit.initial")]
    more = report["errors"][pair("credit.initial")]
    other = report["errors"][pair("follow.final")]
    lines.extend([
        "", "## What we can conclude", "",
        f"Credit and Follow differed by **one hit**. Credit corrected {other['rescued']} of "
        f"Follow’s mistakes and gave up {other['lost']} correct choices. The difference is unresolved. "
        f"Credit’s second read added {more['rescued']-more['lost']} hits. Its adjusted p of "
        f"{two['adjusted']:.5f} misses the 0.05 criterion. Its loss gain was "
        f"{report['loss'][pair('credit.initial')]['mean']:.6f} nats, below the 0.01 threshold.", "",
        f"Overall, {sum(r['meets'] for r in acc.values())} of 18 accuracy comparisons passed. "
        f"The selected blend reduced contextual loss from {base['nll']:.6f} to {lead['nll']:.6f} nats. "
        "These ordinary development histories were used in earlier studies. Report them separately "
        "from the first 64. The results do not isolate the training mechanism or measure generated answers.", "",
        "## Checks and scope", "",
        "The [verifier](greedy.py) reuses the [first comparison’s arithmetic](../mixture_transfer/greedy.py) "
        "with this group’s IDs, denominators and fixed-reference digests. It reconciles hit counts, "
        "overlapping corrections, document signs, domain totals and the omission of each strongest win. "
        "It reapplies Holm correction to 18 contrasts per metric and accounts for both planned groups. "
        "The intervals resample documents within domains and are pointwise. "
        f"Across all 16 predictions the largest mean loss discrepancy against [the fixed calculation]"
        f"(mix-fixed-rest.json) was {gap:.6e} nats. "
        f"The reported maximum individual discrepancy was {report['maximum']:.6e} nats. "
        "The release supplies aggregates. Recomputing predictions, raw sign tests and resamples requires private data.", "",
        f"Source SHA-256 `{PIN}`.", "",
        "Run from `experiments/icml2027`.", "",
        "~~~bash", "python -B -m mixture_followup.greedy | cmp - mixture_followup/GREEDY.md",
        "python -B -m unittest discover -s mixture_followup/tests -p test_dense.py", "~~~",
    ])
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    print(render(), end="")
