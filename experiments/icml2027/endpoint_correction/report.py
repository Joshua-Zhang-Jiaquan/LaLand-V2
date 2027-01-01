"""Standard-library public report on same-weights development comparisons."""

from argparse import ArgumentParser
from . import ARMS, HERE, fetch, validate, need
from .stats import DOMAINS, GAINS


LABELS = {
    "total": "Full correction",
    "state": "State alone",
    "bias": "Bias alone",
    "interaction": "Interaction",
    "no_pointer": "Full correction without pointer",
}


def interval(row):
    lo, hi = row["ci95"]
    return f"{row['mean']:+.7f} [{lo:+.7f}, {hi:+.7f}]"


def tables(archives):
    need(tuple(archives) in (("F2",), ARMS), "expected F2, then H2")
    checked = {
        a: validate(fetch(HERE / "evidence" / (a + ".json"), pin))
        for a, pin in archives.items()
    }
    need(
        all(data["header"]["arm"] == a for a, data in checked.items()),
        "reader mismatch",
    )
    for key in (
        "protocol",
        "step",
        "cases",
        "seed",
        "torch",
        "precision",
        "implementation",
    ):
        need(
            len({x["header"][key] for x in checked.values()}) == 1,
            "unmatched reader software",
        )
    yield "# Holding the 10B checkpoint fixed\n"
    yield (
        "[Design](DESIGN.md) · [Paired training comparison](../wide_language/TABLES.md)\n"
    )
    yield (
        "Positive effects mean lower text loss with the correction. The primary measurement uses F2 at 16K. All interventions share the same trained weights within each reader. The last column subtracts the 4K effect from the 16K effect. Each suffix has 256 targets.\n"
    )
    yield "| Reader | Effect | 4K | 16K | Change with extra history |"
    yield "|---|---|---:|---:|---:|"
    for a, data in checked.items():
        s = data["summary"]["gains"]
        for k in GAINS:
            yield f"| {a} | {LABELS[k]} | " + " | ".join(
                interval(s[w][k]) for w in ("short", "long", "change")
            ) + " |"
    yield "\nEach estimate uses nats per target. The brackets give pointwise paired 95% intervals from 10,000 resamples of whole documents within the four domains. The sum of state alone, bias alone and interaction equals the full correction. These intervals exclude seed variation.\n"
    yield "## What changes across documents?\n"
    yield "| Reader | Width | English | Chinese | Math | QA | Positive / negative / tied |"
    yield "|---|---|---:|---:|---:|---:|---:|"
    for a, r in checked.items():
        for w, title in (("short", "4K"), ("long", "16K"), ("change", "Change")):
            t = r["summary"]["gains"][w]["total"]
            count = " / ".join(str(t[c]) for c in ("positive", "negative", "tied"))
            yield f"| {a} | {title} | " + " | ".join(
                f"{t['by_domain'][d]:+.7f}" for d in DOMAINS
            ) + f" | {count} |"
    yield "\n## CPU baselines and training record\n"
    yield "| Reader | Width | Neither | State only | Bias only | Live | GPU live | Mean CPU − GPU | Mean absolute | Max absolute |"
    yield "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    for a, data in checked.items():
        for w, title in (("short", "4K"), ("long", "16K")):
            t = data["summary"]["losses"][w]
            d = data["drift"][w]
            levels = " | ".join(
                f"{t[k]['mean']:.7f}"
                for k in ("neither", "state_only", "bias_only", "live")
            )
            yield (
                f"| [{a}](evidence/{a}.json) | {title} | {levels} | {d['training_report']:.7f} | {d['cpu_minus_report']:+.7f} | {d['mean_abs']:.7f} | {d['max_abs']:.7f} |"
            )
    yield "\nEach intervention and its baseline use the same CPU path. The GPU column is a separate reproduction check. The reader scores the original 256 documents in the later stages. The 236-document panel used in early training and the 40 long constructed histories are distinct."


if __name__ == "__main__":
    p = ArgumentParser(allow_abbrev=False)
    p.add_argument("--f2", required=True)
    p.add_argument("--h2")
    args = p.parse_args()
    archives = {"F2": args.f2}
    if args.h2 is not None:
        archives["H2"] = args.h2
    print("\n".join(tables(archives)))
