"""Render the registered query-count study from one independently witnessed aggregate."""

from argparse import ArgumentParser
from pathlib import Path

from . import ARMS, DIFF, GROUPS, TERMS, criteria, load

LABELS = ("Intact NLL advantage", "Two-read length gain", "Two-read identity gain",
          "Extra length gain", "Extra identity gain")
FAMILIES = {"flat": "F2 vs F1", "hierarchy": "H2 vs H1", DIFF: "H minus F"}


def ci(row):
    vals = (row["mean"], *row["ci95"])
    return "{} [{}, {}]".format(*(f"{v:+.6g}" if v else "0" for v in vals))


def table(lines, title, headings, rows):
    lines.extend((f"## {title}", "", "| " + headings + " |", "|---" * len(headings.split("|")) + "|"))
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    lines.append("")


def render(path, witness, details=False):
    d = load(path, witness)
    primary = d["primary"]["all"]
    flags = d["exploratory_criteria"]
    items = [(g, title, k) for g in GROUPS for title, k in zip(LABELS, criteria(g))]
    outcomes = [sum(flags[g][k] for k in criteria(g)) for g in GROUPS]
    lines = [
        "# Does a second trained query add value from distant history?", "",
        f"At step 11,394 the primary F2 vs F1 comparison met **{outcomes[0]} of 5** criteria. The separate H2 vs H1 comparison met **{outcomes[1]} of 5**. All five unrounded lower 95% limits must exceed zero with the pointer enabled and all positions pooled. This exploratory result cannot select a model.",
        "",
        "CPU BF16 scores are negative log likelihood (NLL) in nats per target. Intact advantage is one-read minus two-read loss. Length gain is 65,536-token loss minus intact 131,072-token loss. Identity gain replaces the first 65,280 tokens with the partner’s opening and subtracts intact loss. A 256-token buffer separates the exchange from the final 65,536 tokens. Extra gains are the two-read gain minus the one-read gain. Positive values favor the two-read predictor or intact history.", "",
        "The paired change is step 11,394 minus 10,882 on the same histories. The earlier checkpoint used a registered 131K probe beyond its 65K training width. Pointer-off disables copying during scoring. Only the first numeric column determines the verdicts.", "",
    ]
    table(lines, "Registered comparisons", "Family | Quantity | 11,394 [95% CI] | Pass | 10,882 [95% CI] | Paired change [95% CI] | 11,394 pointer off [95% CI]",
          ((FAMILIES[g], name, ci(primary[k]), "Yes" if flags[g][k] else "No", ci(d["first"]["all"][k]),
            ci(d["change"]["all"][k]), ci(primary[k.replace("live.", "off.")])) for g, name, k in items))
    lines += ["The 36 reciprocal pairs have equal weight. Three are English and 33 are math. Signs count pair effects above +1e−12, below −1e−12 and within those limits. Each block has one initial and 31 later positions.", ""]

    def detail(group, name, key):
        x = primary[key]
        return (FAMILIES[group], name, *(f"{x['by_domain'][s]:+.6g}" for s in ("en", "math")),
                f"{x['positive']} / {x['negative']} / {x['ties']}",
                *(ci(d["primary"][s][key]) for s in ("first", "later")))

    table(lines, "Primary effects by domain and slot", "Family | Quantity | English | Math | + / − / tied | First [95% CI] | Later [95% CI]",
          (detail(*item) for item in items))
    table(lines, "Native loss at 11,394", "Arm | 65K [95% CI] | Intact [95% CI] | Exchanged [95% CI]",
          ((arm, *(ci(primary[f"live.{arm}.native.{k}"]) for k in ("short", "intact", "exchange"))) for arm in ARMS))
    lines += ["The trained advantage equals the gap when both models make one query plus the effect of activating query two in the two-read weights. The remaining gap includes the learning trajectory. H minus F subtracts the flat comparison from the hierarchical comparison. Compute placement also differs, so this contrast cannot isolate a hierarchy parameter.", ""]
    table(lines, "Decomposition at 11,394", "Family | Quantity | Trained [95% CI] | Both use one query [95% CI] | Activate query two [95% CI] | Activate query two with pointer off [95% CI]",
          ((name, title, *(ci(primary[f"live.{g}.{term}.{k}"]) for term in TERMS),
            ci(primary[f"off.{g}.inference.{k}"])) for g, name in FAMILIES.items()
           for k, title in zip(("intact", "length", "identity"), (LABELS[0], *LABELS[3:]))))
    lines += [
        "Both checkpoints precede first scheduled exposure at step 11,395. These 72 repeatedly examined training histories supply 18,432 targets. Intervals use 10,000 shared stratified whole-pair draws at seed 42. They describe this panel and omit training seed variation, repeated inspection and adjustment for multiple comparisons. No held-out score or hardware speed follows.", "",
        "[Registration](../reader_transfer_131/DESIGN.md) · [F2 reference](../source_131/README.md) · [Audit limits](README.md)", "",
        f"Aggregate SHA-256 `{witness}`",
    ]
    if details:
        for label, title in (("primary", "11,394"), ("first", "10,882"), ("change", "Paired change")):
            for slot in ("all", "first", "later"):
                table(lines, f"{title} · {slot}", "Quantity | Estimate [95% CI] | English | Math | + / − / tied",
                      ((k, ci(x), f"{x['by_domain']['en']:+.6g}", f"{x['by_domain']['math']:+.6g}",
                        f"{x['positive']} / {x['negative']} / {x['ties']}")
                       for k, x in sorted(d[label][slot].items())))
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    cli = ArgumentParser(allow_abbrev=False, description=__doc__)
    cli.add_argument("aggregate", type=Path)
    cli.add_argument("--sha256", required=True)
    cli.add_argument("--details", action="store_true", help="append every verified effect and slot")
    args = cli.parse_args()
    try:
        print(render(args.aggregate, args.sha256, args.details), end="")
    except (ValueError, OSError) as exc:
        cli.error(str(exc))
