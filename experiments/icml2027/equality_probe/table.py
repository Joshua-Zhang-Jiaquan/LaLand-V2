"""Display all final seeded fits. No torch import, graphics server or candidate set."""
from argparse import ArgumentParser
from pathlib import Path

from . import binding
from .design import ARMS, LENGTHS, inventory, modes
from .summary import read, need


NAMES = {"intact": "Intact", "no_memory": "Neither", "no_linear": "Linear off",
         "no_sparse": "Sparse off", "no_feedback": "Feedback off"}


def _effect(z, scale=1.0):
    lo, hi = z["ci95"]
    def fmt(x):
        return f"{scale*x:+.3g}" if x else "0"
    return f"{fmt(z['mean'])} [{fmt(lo)}, {fmt(hi)}]"


def render(r):
    need(r["seed"] == 42 and r["updates"] == 192 and r["generated_only"] is True
         and r["device"] == "cpu" and r["version"] == "tiny-equality-v1"
         and r["design"] == inventory() and r["secondary"] == binding.inventory())
    s = r["primary"]
    need(s["bootstrap"]["draws"] == 10000 and s["bootstrap"]["families"] == 24)
    lines = [
        "# Can a short predictive loop compare two retrieved bits?", "",
        "[Design](DESIGN.md) · [Fixed counts and competing records](BINDING.md) · "
        "[Implementation and limitations](README.md)", "",
        f"Each reader has {r['parameters']:,} parameters including the unused pointer. "
        "It received 192 generated four-row batches with a single supervised token per row. "
        "The four fits start from identical parameters. P starts each prediction at zero. "
        "D starts at Gaussian noise and uses DDIM. The digit is the count of state transitions. "
        "All runs use one CPU thread, FP32 and training seed 42.", "",
        "## Training loss by successive blocks of 32 updates", "",
        "| Arm | 1–32 | 33–64 | 65–96 | 97–128 | 129–160 | 161–192 | "
        "Clipped updates | Retrieval misses / 768 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ARMS:
        t = r["training"][arm]
        need(max([*t["max_error"].values(), *t["binding_error"].values()]) <= 0.00002)
        means = " | ".join(f"{v:.4f}" for v in t["mean_nll_32"])
        lines.append(f"| {arm} | {means} | {t['clipped']} | {t['misses']} |")
    lines += ["", "## New backgrounds", "",
              "Hits require both edited page addresses. Greedy uses all 96 logits. "
              "A family passes Greedy 4/4 when all four answers are exact and Signs 4/4 when "
              "all four binary comparisons are strictly correct. Mean signed margin measures "
              "the interaction of the two values. A larger margin favors the equality rule. "
              "NLL is in nats per predicted answer token.", ""]
    for n in LENGTHS:
        arms = s["lengths"][str(n)]["arms"]
        lines += [f"### {n:,} prefix positions", "",
                  "| Reader | Condition | Both pages / 96 | NLL | Greedy / 96 | "
                  "Greedy 4/4 / 24 | Signs 4/4 / 24 | Margin |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"]
        for arm in ARMS:
            for m in modes(arm):
                z = arms[arm][m]
                need(abs(z["accuracy"]*96 - z["greedy_correct"]) < 1e-9
                     and abs(z["all_greedy"]*24 - z["greedy_families"]) < 1e-9
                     and abs(z["all_strict"]*24 - z["strict_families"]) < 1e-9)
                hits = z["hit_rows"] if m == "intact" else "—"
                lines.append(f"| {arm} | {NAMES[m]} | {hits} | {z['nll']:.5f} | "
                             f"{z['greedy_correct']} | {z['greedy_families']} | "
                             f"{z['strict_families']} | {z['signed_margin']:+.3g} |")
        lines.append("")
    lines += ["## Paired effects", "",
              "Differences subtract the right-hand condition from the left. Negative NLL and "
              "positive accuracy favor the left. The last two comparisons use the same trained "
              "weights on each side. Intervals are pointwise over generated backgrounds, "
              "conditional on one training seed. Accuracy uses percentage points.", "",
              "| Prefix | Comparison | NLL difference [95%] | Accuracy difference [95%] | "
              "Margin difference [95%] |", "|---:|---|---:|---:|---:|"]
    for n in LENGTHS:
        pairs = s["lengths"][str(n)]["contrasts"]
        for tag in ("P2-P1", "D2-D1", "P2-no_feedback", "D2-no_feedback"):
            v = pairs[tag]
            label = tag.replace("-", " minus ").replace("no_feedback", "feedback off")
            lines.append(f"| {n:,} | {label} | {_effect(v['nll'])} | "
                         f"{_effect(v['accuracy'],100)} | {_effect(v['signed_margin'])} |")
    lines += ["", "## Four records with invariant counts", "",
              "For each of 12 fresh layouts, the same archive is queried four ways. "
              "Each query is repeated with four assignments. Each assignment keeps both value "
              "counts at two. A perfect layout requires all 16 greedy answers. Strict layouts "
              "require the correct binary sign throughout. The per-layout minimum signs are "
              "reported as signed logit margins below.", "",
              "| Reader | Condition | Hits / 192 | NLL | Greedy / 192 | "
              "Fixed query 4/4 / 48 | Fixed archive 4/4 / 48 | Perfect / 12 | Strict / 12 |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    trailing = []
    for arm in ARMS:
        for mode in ("intact", "no_memory"):
            b = r["binding"][arm][mode]
            minima = b["minimum_signed_margin"]
            need(len(minima) == 12 and b["strict_layouts"] == sum(x > 0 for x in minima))
            hits = b["hits"] if mode == "intact" else "—"
            lines.append(f"| {arm} | {NAMES[mode]} | {hits} | {b['nll']:.5f} | "
                         f"{b['correct']} | {b['fixed_queries']} | {b['fixed_archives']} | "
                         f"{b['perfect_layouts']} | {b['strict_layouts']} |")
            trailing.append(f"| {arm}, {NAMES[mode]} | "
                            + " | ".join(f"{v:+.3f}" for v in minima) + " |")
    lines += ["", "| Minimum per layout | " + " | ".join(str(i) for i in range(1, 13)) + " |",
              "|---|" + "---:|" * 12, *trailing, "",
              "The layouts differ from the two-record fits in offset, cue distribution and number "
              "of records. A positive two-record result alone can reflect a counting shortcut. "
              "These synthetic tests never use an evaluation document or campaign checkpoint. "
              "They cannot justify longer training, predict 524K accuracy or estimate device cost."]
    return "\n".join(lines)


if __name__ == "__main__":
    p = ArgumentParser(allow_abbrev=False)
    p.add_argument("--sha256", required=True)
    args = p.parse_args()
    print(render(read(Path(__file__).with_name("result.json"), args.sha256)))
