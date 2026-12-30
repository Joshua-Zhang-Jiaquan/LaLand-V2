"""Rebuild the public panel from pinned screen exports. No case data."""

from pathlib import Path
import argparse
from ops.controller import read, digest, require
from ops.report import DOMAINS


def count(x):
    return "—" if x is None else str(x)


def stats(result):
    dev = result["intervals"][-1]["development"]
    language = dev["metrics"]
    link = dev["linked"]["overall"]
    tasks = dev["linked"]["tasks"]
    probes = [dev["domains"][d] for d in DOMAINS[:2]]
    require(
        link["queries"] == 512
        and all(tasks[t]["queries"] == 128 for t in ["span", "update", "math", "related"])
        and link["tokens"] == 1999
        and abs(language["long"]["nll"] - dev["causal"]) < 1e-9,
        "unexpected exposure",
    )
    controls = result["recipe"]["model"] == "controls"
    p = result["profiles"][0]
    telemetry = p["telemetry"]
    hour = result["receipt"]["scheduler_gpu_hours"]
    mass = p["cost"].get("mass_audit")
    return dict(
        nll=language["long"]["nll"],
        short=language["short"]["nll"],
        effect=language["short_minus_full_nll"],
        bits=language["long"]["bits_per_byte"],
        live=link["learned"]["causal_nll"],
        linked=round(link["learned"]["exact"] * 512),
        complete=link["complete_hits"],
        tasks=[
            round(tasks[k]["learned"]["exact"] * 128) for k in ("span", "update", "math", "related")
        ],
        net=[v["net"] for v in probes],
        regions=[v["region_hit"] for v in probes],
        positions_per_second=p["profile"]["training_throughput"],
        gpu=telemetry["mean_util_pct"],
        mem=telemetry["mean_memory_fraction"] * 100,
        board=telemetry["mean_board_gib"],
        matrix=p["cost"]["estimated_per_gpu_matrix_tflops"],
        flagged=mass["flagged"] if mass else None,
        params=result["params"] / 1e6,
        hours=hour,
        model="control" if controls else "research",
    )


def render(root):
    pairs = read(root / "paired.json")
    require(
        pairs["split"] == "development" and pairs["seed"] == 42 and pairs["step"] == 512,
        "wrong audit",
    )
    language = []
    memory = []
    cost = []
    contrasts = []
    total = 0
    for slot, r in sorted(pairs["runs"].items()):
        name = r["arm"]
        file = root / (name + ".json")
        result = read(file)
        require(
            digest(file) == r["report"]
            and result["checkpoint"] == r["checkpoint"]
            and result["recipe"]["id"] == name
            and name[1:3] == slot,
            "result changed",
        )
        a = stats(result)
        total += a["hours"]
        label = f"[{name[1:-4]}]({name}.json)"
        language.append(
            f"| {label} | {a['short']:.4f} | {a['nll']:.4f} | {a['effect']:+.4f} | {a['bits']:.4f} | {a['live']:.4f} | {a['linked']} |"
        )
        breakdown = " | ".join(str(n) for n in a["tasks"])
        regions = " / ".join(count(n) for n in a["regions"])
        net = " / ".join(count(n) for n in a["net"])
        memory.append(f"| {slot} | {count(a['complete'])} | {breakdown} | {regions} | {net} |")
        cost.append(
            f"| {slot} | {a['params']:.2f} | {a['positions_per_second']:,.0f} | {a['gpu']:.2f}% | {a['board']:.2f} | {a['mem']:.2f}% | {a['matrix']:.1f} | {count(a['flagged'])} | {a['hours']:.3f} |"
        )
    for key, row in sorted(pairs["contrasts"].items()):

        def cell(v, scale=1):
            lo, hi = v["ci95"]
            return f"{v['estimate']*scale:+.4f} [{lo*scale:+.4f}, {hi*scale:+.4f}]"

        contrasts.append(
            f"| {key} | {cell(row['language']['long_nll'])} | {cell(row['linked']['learned_causal_nll'])} | {cell(row['linked']['learned_exact'],100)} |"
        )
    lines = [
        "# Matched 16K development screens",
        "",
        "The [frozen S17 reader comparison](SHARED.md) tests one shared page pair. Its 363/512 "
        "outcome uses a post hoc ID reader and has no role in the training leaderboard.",
        "",
        f"{len(language)} verified component and control runs after the six [objective runs](../objective/README.md). "
        f"Each consumed 268,435,456 positions at seed 42. Combined scheduling cost for the rows below was {total:.3f} H100-hours. "
        "These comparisons hold positions fixed. Training time, teacher cost, supervision and decoding can differ. "
        "All screens are exploratory. No confirmation or benchmark cases enter this table.",
        "",
        "The [first state comparison](STATE.md) tracks equal exposure and the initial clock crossing. "
        "The [routing interventions](CONDITIONAL.md) reuse three frozen readers. "
        "S23 and S24 alone use the [teacher placement adapter](../../../experiments/icml2027/ops/LATENT.md). "
        "Every screen has a fixed source, data and checkpoint identity. The comparisons share the seed "
        "and data order. Modules initialized after an architectural change can draw different initial weights.",
        "",
        "## Language and answers",
        "",
        "The text panel scores identical 256-token suffixes in 256 documents across four domains. NLL is in natural units per token. "
        "Positive 4K minus 16K favors longer context. Linked NLL scores 1,999 answer tokens with the correct preceding tokens available. "
        "Exact requires free generation of each whole answer before showing any correct answer tokens.",
        "",
        "| Run | 4K NLL | 16K NLL | 4K − 16K | Bits/byte | Linked NLL | Exact of 512 |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *language,
        "",
        "## Retrieval and generation",
        "",
        "The first column of counts requires all evidence pages for a question. Each of the next four columns counts exact answers out of 128. "
        "The last two columns use separate English and Chinese single-key probes with 20 questions per language. Net is exact minus exact with evidence removed. "
        "A dash means that an explicit route or a subtraction counter is unavailable.",
        "",
        "| Slot | All pages of 512 | Span | Update | Math | Related | Regions EN / ZH | Net EN / ZH |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *memory,
        "",
        "## Paired changes",
        "",
        "The left slot minus the right slot measures each contrast. Lower NLL and higher exact are favorable. "
        "Intervals are the middle 95% of 10,000 paired document bootstrap draws stratified by domain or language and task. "
        "The 512 questions share 32 documents. These intervals describe variation within this panel, with a single seed and no multiplicity correction. "
        "When all trials fail, the bootstrap cannot quantify uncertainty about future successes. "
        "See the [registered comparisons](../../../experiments/icml2027/campaign/README.md) and [full estimates](paired.json).",
        "",
        "| Slots | Text NLL at 16K | Linked NLL | Linked exact in percentage points |",
        "|---|---:|---:|---:|",
        *contrasts,
        "",
        "## Eight-H100 profiles",
        "",
        "Rates cover 100 synchronized updates after 20 warmups. The matrix estimate applies the sampled update's operator counts to that window and includes replay. "
        "GPU busy measures time with running kernels. Board use averages telemetry over time and GPUs. Flags count suspect sampled background coordinates. "
        "The final column includes startup, development and checkpoint time within each successful job. "
        "It excludes the separate teacher preparation and subsequent scoring jobs.",
        "",
        "| Slot | Params M | Positions/s | GPU busy | GiB/card | Board use | Matrix TFLOP/s/card | Flags | H100-hours |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *cost,
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    print(render(parser.parse_args().root), end="")
