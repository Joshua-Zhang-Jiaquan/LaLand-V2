"""Render public matched tables from independently reconciled aggregate files."""

import argparse
from pathlib import Path

from ops.controller import require, read
from campaign.matrix import check_objective
from .objectives import DESIGN


def render(root, serial=None):
    overall = read(root / "objectives.json")
    winner = check_objective(overall)
    lines = [
        "# Which weights should train the reader?",
        "",
        f"The preregistered development rule selected **{winner}** out of six objective recipes. "
        "The ranking uses the 40-document single-key panel and 256 text documents, all at update 512. "
        "A recipe is eligible only when short-context masked CE stays within 2% of a0r0 on every domain. "
        "Eligible runs are ordered by net exact, linked first-token loss and then text block-start loss.",
        "",
        "Every run used 199,635,840 parameters, seed 42, 268,435,456 positions and 8 H100s. "
        "All runs followed the same optimizer horizon. The two flags turn on separate answer and routing normalizers. "
        "Both coefficients are attenuated by 16,384 in a0r0. The suffix gives the answer weight in percent.",
        "",
        "## Development selection",
        "",
        "| Recipe | Masked CE | Block-start NLL | Worst short change | Regions | Pages | Net exact | Linked first NLL | Eligible |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    if winner != "a0r0":
        effects = overall["contrasts"][winner + "_minus_a0r0"]

        def gap(key):
            effect = effects[key]
            low, high = effect["ci95"]
            return f"{effect['estimate']:+.4f} [{low:+.4f}, {high:+.4f}]"

        note = [
            "![Paired development effects and per-domain short CE](objective.svg)",
            "",
            f"For {winner} minus a0r0 the linked first-token change was {gap('linked_first_nll')} "
            f"and the text block-start change was {gap('block_start_nll')} nats. "
            "The ranking determines the next diagnostic recipe. A useful language improvement still requires separate evidence.",
            "",
        ]
        lines[4:4] = note
    profiles = []
    for key in DESIGN:
        score = overall["arms"][key]
        trace = read(root / f"obj-{key}-s42.json")
        require(trace["checkpoint"] == overall["checkpoints"][key], "mixed records")
        final = trace["intervals"][-1]["development"]
        require(abs(final["masked_ce"] - score["masked_ce"]) < 1e-7, "different endpoints")
        lines.append(
            f"| [{key}](obj-{key}-s42.json) | {score['masked_ce']:.4f} | {score['block_start_nll']:.4f} "
            f"| {max(score['short_relative'].values()):+.2%} | {score['region_count']} "
            f"| {score['selected_count']} | {score['net_count']} | {score['linked_first_nll']:.4f} "
            f"| {'yes' if score['eligible'] else 'no'} |"
        )
        p = trace["receipt"]
        m = p["timed"]
        profiles.append(
            f"| {key} | {trace['profile']['median_throughput']:,.0f} | {m['mean_util_pct']:.2f}% "
            f"| {m['mean_board_gib']:.2f} | {m['mean_memory_fraction']:.2%} "
            f"| {p['telemetry']['mean_util_pct']:.2f}% | {p['scheduler_gpu_hours']:.3f} |"
        )
    lines += [
        "",
        "Region, page and net counts use 40 cases. Net exact subtracts exact recovery with the evidence removed. "
        "Block-start NLL scores the first token of each of eight masked blocks per text suffix.",
        "",
        "## Paired loss effects",
        "",
        "| Contrast | Masked CE | Block-start NLL | Linked first NLL |",
        "|---|---:|---:|---:|",
    ]
    for name in ("answer_main", "router_main", "interaction", "w5_minus_w1", "w10_minus_w1"):

        def cell(metric):
            x = overall["contrasts"][name][metric]
            lo, hi = x["ci95"]
            return f"{x['estimate']:+.4f} [{lo:+.4f}, {hi:+.4f}]"

        lines.append(
            f"| {name} | {cell('masked_ce')} | {cell('block_start_nll')} | {cell('linked_first_nll')} |"
        )
    lines += [
        "",
        "Main effects average over the other toggle. Interaction equals a1r1 − a1r0 − a0r1 + a0r0. "
        "A negative change favors treatment. The [paired intervals](objectives.json) use 10,000 document draws stratified by domain. "
        "They describe variation within this development panel at a single training seed.",
    ]
    if serial:
        scores = read(serial)
        by_hash = {r["checkpoint"]["sha256"]: r for r in scores["measurements"]}
        require(set(by_hash) == set(overall["checkpoints"].values()), "wrong serial checkpoints")
        lines += [
            "",
            "## Independent causal scores",
            "",
            "The same 256-token suffix is scored one token at a time after each prefix. "
            "The separate linked panel contains 512 questions across 32 other documents. "
            "Its 1,999 answer tokens are weighted by token count. The forced run gives the reader the required pages.",
            "",
            "| Recipe | 4K text | 16K text | Linked live | Linked forced | Complete page hits | Live exact | Forced exact |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for key in DESIGN:
            item = by_hash[overall["checkpoints"][key]]
            text = item["language"]["metrics"]
            linked = item["linked"]["overall"]
            require(linked["queries"] == 512 and linked["tokens"] == 1999, "different linked data")
            live, forced = linked["learned"], linked["oracle"]
            lines.append(
                f"| {key} | {text['short']['nll']:.4f} | {text['long']['nll']:.4f} "
                f"| {live['causal_nll']:.4f} | {forced['causal_nll']:.4f} "
                f"| {linked['complete_hits']} | {live['exact']*512:.0f} | {forced['exact']*512:.0f} |"
            )
        if "linked_vs_reference" in scores:
            delta = scores["linked_vs_reference"]["obj-a1r1-w5-s42"]["learned_causal_nll"]
            low, high = delta["ci95"]
            lines += [
                "",
                f"The selected 5% recipe changes live answer NLL by {delta['estimate']:+.4f} nats per token "
                f"relative to a0r0 (paired 95% interval [{low:+.4f}, {high:+.4f}]). "
                "For these intervals we resample four documents within each language and task, "
                "keeping the 16 questions per document together. The 40 single-key probes in the first table "
                "use different prompts and score just the first token for this contrast. "
                "The lower loss on the larger panel did not produce a single exact answer, even with forced evidence.",
            ]
        lines += ["", "See the [serial replay and all paired contrasts](score-objectives.json)."]
    lines += [
        "",
        "## H100 measurements",
        "",
        "| Recipe | Positions/s | GPU busy | GiB/card | Board use | Whole-job busy | H100-hours |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *profiles,
        "",
        "Throughput is the median across updates 21–120. GPU busy and board memory are means over per-card time samples "
        "during those updates. Whole-job utilization includes startup, saves and evaluation. The scheduler supplies billed hours. "
        "GPU activity describes time with running kernels and does not measure arithmetic efficiency.",
        "",
        "Run [the objective analysis](../../../experiments/icml2027/campaign/README.md) and then "
        "`python -m analysis_dev.objective_table --root DIRECTORY` on those verified exports. "
        "Add `--serial DIRECTORY/score-objectives.json` after the frozen scoring job is reconciled.",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--serial", type=Path)
    args = cli.parse_args()
    print(render(args.root, args.serial), end="")
