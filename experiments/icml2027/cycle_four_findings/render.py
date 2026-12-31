"""Render a public, reproducible evidence summary without importing the training stack."""

from pathlib import Path
from math import isclose, isfinite
from hashlib import sha256
import argparse
import json
import importlib.util

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
source = BASE / "window_gain" / "midcheck.py"
spec = importlib.util.spec_from_file_location("cycle_four_midcheck", source)
midcheck = importlib.util.module_from_spec(spec)
spec.loader.exec_module(midcheck)

ARMS = ("F1", "F2", "H1", "H2")


def require(ok, why):
    if not ok:
        raise ValueError(why)


def match(x, y):
    require(isclose(x, y, abs_tol=2e-7, rel_tol=0), "unpaired estimates")


def interval(record, name="mean"):
    value = record[name]
    lo, hi = record["ci95"]
    require(all(map(isfinite, (lo, hi, value))) and lo <= hi, "bad limits")
    return f"{value:+.5f} [{lo:+.5f}, {hi:+.5f}]".replace("-", "−")


class Evidence:
    """All links and source commitments refer to public aggregates in this tree."""

    def __init__(self):
        self.files = {}

    def load(self, key):
        path = BASE / (key + ".json")
        require(
            path.is_file()
            and not path.is_symlink()
            and path.resolve().is_relative_to(BASE),
            "aggregate missing or redirected",
        )
        data = path.read_bytes()
        self.files[key + ".json"] = sha256(data).hexdigest()
        return json.loads(data)

    def accounting(self, through, speed):
        qualification = self.load("efficiency_v4/through-8954")
        credit = sum(qualification["measured"][k]["credited_hours"] for k in ARMS)
        require(
            qualification["through"] == 8954
            and set(qualification["measured"]) == set(ARMS)
            and round(credit, 4) == 132.2453,
            "qualification credit",
        )
        text = [
            f"The saved optimizer trajectory totals **{speed['credited_hours']:.2f} H100-hours** "
            f"across all four readers. The overlapping trainer clock totals {speed['trainer_hours']:.2f} "
            "H100-hours. It also includes recorded work outside optimizer updates."
        ]
        if through >= 9728:
            cut = self.load("restart_audit/stopped")
            reserve = self.load("restart_audit/reservation")
            clocks = self.load("efficiency_v4/steady-9728")
            totals = cut["totals"]
            match(clocks["credited_hours"], totals["retained_optimizer_h"])
            match(clocks["trainer_hours"], totals["recorded_trainer_h"])
            require(
                cut["step"] == reserve["step"] == 9728
                and reserve["stop"] == 10882
                and reserve["prior"] == self.files["restart_audit/stopped.json"]
                and totals["unsaved_updates"] == 401
                and totals["unsaved_positions"] == 401 * 1048576,
                "restart custody",
            )
            match(
                sum(cut["reader"][k]["unsaved_optimizer_h"] for k in ARMS),
                totals["unsaved_optimizer_h"],
            )
            text.extend(
                [
                    "",
                    f"At [recovery admission](../restart_audit/README.md), **{credit:.4f} of 500 "
                    "optimizer H100-hours** were verified from completed allocations. At step 9,728, "
                    f"{totals['retained_optimizer_h']-credit:.4f} additional saved optimizer hours came from "
                    "the interrupted jobs. They are excluded from that admission credit. Another "
                    f"{totals['unsaved_optimizer_h']:.4f} hours across 401 unsaved updates were discarded. "
                    "The admission figure is a historical snapshot. Live job charges and reservations "
                    "are accounted for separately.",
                ]
            )
        return text

    def reference_update(self, through, check):
        if through < 9728:
            return []
        late = self.load("shared_interruption/paired-9728")
        block = late["results"]
        ref = "Qwen3.5-4B"
        require(
            late["step"] == 9728
            and late["earlier"] == self.files["shared_text/paired-8834.json"]
            and late["interruption"] == self.files["restart_audit/stopped.json"]
            and block["documents"] == check["documents"]
            and block["target_bytes"] == check["target_bytes"],
            "reference interval custody",
        )
        match(block["models"][ref]["bpb"], check["models"][ref]["bpb"])
        gap = block["differences"]["F2_minus_" + ref]
        now = block["models"]["F2"]["bpb"]
        match(gap["change"], now - block["models"][ref]["bpb"])
        delta = late["paired_change"]["F2_gap_change"]
        match(delta["mean"], now - check["models"]["F2"]["bpb"])
        return [
            f"At [step 9,728](../shared_interruption/README.md), the same F2 panel scored **{now:.5f}** "
            f"bits per byte. Its change was {interval(delta)} and its remaining deficit was "
            f"{interval(gap,'change')} bits per byte. This fixed panel is too small for a general "
            "benchmark claim. [Four-domain figure](../shared_figure/shared-9728.svg)",
            "",
        ]

    def track(self, through):
        require(9088 <= through <= 10880 and through % 128 == 0, "wrong reporting cut")
        series = []
        for step in range(9088, through + 1, 128):
            midcheck.verify(step)
            dev = self.load(f"window_gain/evidence/ordinary-{step}")
            perf = self.load(f"efficiency_v4/steady-{step}")
            total = self.load(f"efficiency_v4/through-{step}")
            require(
                dev["training_width"] == 65536
                and dev["scoring_width"] == 16384
                and dev["step"] == perf["through"] == total["through"] == step
                and perf["cards_per_job"] == 8
                and perf["seed"] == dev["seed"] == 42
                and dev["draws"] == 10000,
                "incompatible training snapshot",
            )
            if series:
                require(
                    dev["positions"] - series[-1][0]["positions"] == 128 * 1048576
                    and perf["credited_hours"] > series[-1][1]["credited_hours"],
                    "nonmonotonic progress",
                )
            series.append((dev, perf, total))
        return series

    def render(self, through):
        anchor = self.load("window_gain/evidence/windows-8954")
        series = self.track(through)
        latest, speed, cumulative = series[-1]
        c = latest["contrasts"]
        rows = []

        def add(*v):
            rows.extend(v)

        add(
            f"# Cycle four through step {through:,}",
            "",
            "All four readers use seed 42. Each uses eight H100s. F is the flat reader. "
            "H separates the higher and lower states. The second read applies a residual "
            "correction. Every score below is a development or diagnostic result.",
            "",
            f"Each reader completed **{latest['positions']:,} training positions**.",
            *self.accounting(through, speed),
            "",
            "## Language quality and the cost of the second read",
            "",
            f"Each [development score](../window_gain/evidence/ordinary-{through}.json) uses "
            "the same final 256 targets per document across two window sizes. The training "
            "window is 65,536. Ordinary development is capped at 16,384. Lower NLL is better.",
            "",
            "| Reader | 16K NLL | 4K minus 16K NLL [95%] | 65K positions/s | Busy | GiB/card |",
            "|---|---:|---:|---:|---:|---:|",
        )
        for k in ARMS:
            v = speed["arms"][k]
            obs = v["observations"]
            require(obs["snapshots"] > 0 and 0 <= obs["mean_busy"] <= 1, "no samples")
            add(
                f"| {k} | {c[k+'_16K']['mean']:.5f} | {interval(c[k+'_context'])} "
                f"| {v['positions_per_second']:,.0f} | {obs['mean_busy']:.2%} "
                f"| {obs['mean_used_gib']:.2f} |"
            )
        add(
            "",
            f"The [last 128 updates](../efficiency_v4/steady-{through}.json) give synchronized "
            "training throughput per eight-card job. Busy time uses periodic samples within eligible "
            "updates. It cannot measure useful tensor throughput. Across the "
            f"[cumulative training history](../efficiency_v4/through-{through}.json), extra "
            f"update time was {cumulative['update_time_ratio']['F']-1:+.2%} for F2 versus F1 "
            f"and {cumulative['update_time_ratio']['H']-1:+.2%} for H2 versus H1. "
            "These are single runs. Inference cost requires a separate measurement.",
            "",
            "### Change within the 65K training stage",
            "",
            "The F2 edge is F1 minus F2 on identical 16K targets. The context interaction "
            "is the improvement from 4K to 16K on F2 minus that on F1. Both are measured in "
            "nats per target. Positive values favor F2. A reader can predict better at "
            "both widths without gaining more from extra history.",
            "",
            "| Update | F2 NLL | F2 edge [95%] | Context interaction [95%] | Saved optimizer H100-h |",
            "|---:|---:|---:|---:|---:|",
        )
        for dev, perf, _ in series:
            i = dev["step"]
            d = dev["contrasts"]
            add(
                f"| [{i:,}](../window_gain/evidence/ordinary-{i}.json) | {d['F2_16K']['mean']:.5f} "
                f"| {interval(d['F2_vs_F1'])} | {interval(d['F2_vs_F1_context'])} "
                f"| {perf['credited_hours']:.2f} |"
            )
        add(
            "",
            "## Distant history at step 8,954",
            "",
            "The [full-width development check](../window_gain/evidence/windows-8954.json) "
            "uses 40 packed English and Chinese backgrounds, 10,240 targets. The "
            "[membership audit](../member_tail/README.md) found no 65K source member "
            "in this panel. The 4K and 65K readers score the same suffix.",
            "",
            "| Reader on GPU | 4K NLL | 65K NLL | 4K minus 65K [95%] |",
            "|---|---:|---:|---:|",
        )
        packed = anchor["results"]["constructed"]
        require(
            packed["documents"] == 40
            and packed["suffix"] == 256
            and packed["cap"] == 65536,
            "panel drift",
        )
        d = packed["metrics"]["nll"]
        for k in ARMS:
            short = d[k + "_4k"]["mean"]
            long = d[k + "_full"]["mean"]
            match(short - long, d[k + "_gain"]["mean"])
            add(f"| {k} | {short:.5f} | {long:.5f} | {interval(d[k+'_gain'])} |")
        original = self.load("donor_65/evidence/f2-8954")["results"]
        repaired = self.load("cued_65/evidence/f2-8954")["results"]
        local = self.load("member_tail/evidence/comparison")["results"]
        require(
            original["eligible_interpretation"] is True
            and original["targets"] == repaired["targets"] == 10240,
            "CPU parity missing",
        )
        gains = original["effects"]["all"]
        cue = repaired["contrasts"]["live"]["all"]
        member = local["estimates"]["F2_8954"]["all"]
        match(
            gains["original_gain"]["mean"],
            cue["short_nll"]["mean"] - cue["native_nll"]["mean"],
        )
        match(gains["identity_gain"]["mean"], cue["native_identity"]["mean"])
        match(
            gains["original_gain"]["mean"] + cue["repair"]["mean"],
            cue["short_minus_cued"]["mean"],
        )
        match(
            member["live_context"]["mean"] + member["live_cued_gain"]["mean"],
            member["live_cued_context"]["mean"],
        )
        add(
            "",
            "### Which part of the remote read helps?",
            "",
            "In the CPU BF16 [paired swap](../donor_65/README.md), each partner provides "
            "the other’s first 61,440 tokens. The last 4,096 tokens stay fixed. The "
            "[cue rule](../cued_65/README.md) can substitute locally selected addresses "
            "without shortening the writer’s history. All differences below use the same "
            "reader within each row. Positive values favor the second condition.",
            "",
            "| F2 CPU comparison | Nats per target [95%] |",
            "|---|---:|",
            f"| 4K crop minus native 65K | {interval(gains['original_gain'])} |",
            f"| Swapped minus own prefix, native | {interval(cue['native_identity'])} |",
            f"| Native minus cued, 65K | {interval(cue['repair'])} |",
            f"| 4K crop minus cued 65K | {interval(cue['short_minus_cued'])} |",
            f"| Swapped minus own prefix, cued | {interval(cue['cued_identity'])} |",
            "",
            "On the smaller [24 continuous 16K excerpts](../member_tail/README.md), "
            f"4K minus native 16K was {interval(member['live_context'])}. "
            f"4K minus cued 16K was {interval(member['live_cued_context'])}. "
            "These excerpts come from 13 packed rows and are mostly Chinese.",
        )

        state = self.load("copy_state/evidence/development-2048")
        require(
            state["documents"] == 236 and state["targets"] == 60416, "copy panel drift"
        )
        effect = state["results"]["effects"]
        wide = effect["16K"]["all"]
        short = effect["4K"]["all"]
        change = effect["16K_minus_4K"]["all"]["C_minus_D"]
        match(wide["C_minus_D"]["mean"] - short["C_minus_D"]["mean"], change["mean"])
        late_state = self.load("stable_transfer/evidence/development-8834")
        require(
            late_state["documents"] == 236 and late_state["targets"] == 60416,
            "late copy panel drift",
        )
        effect_late = late_state["results"]["effects"]
        late_full = effect_late["16K"]["all"]["C_minus_D"]
        late_edge = effect_late["16K_minus_4K"]["all"]["C_minus_D"]
        match(
            late_full["mean"] - effect_late["4K"]["all"]["C_minus_D"]["mean"],
            late_edge["mean"],
        )
        check = self.load("shared_text/paired-8834")
        require(
            check["documents"] == 16 and check["target_bytes"] == 15312,
            "byte panel drift",
        )
        ref = "Qwen3.5-4B"
        gap = check["differences"]["F2_minus_" + ref]
        values = check["models"]
        match(values["F2"]["bpb"] - values[ref]["bpb"], gap["change"])
        add(
            "",
            "## Local feedback and the external reference",
            "",
            "An [earlier CPU comparison](../copy_state/TRANSFER.md) at step 2,048 used 236 "
            "documents with teacher forcing. The scalar copy state resets every 32 predictions. "
            "The fitted state and coefficients stayed fixed on development. Positive differences "
            "favor the recurrent variant.",
            "",
            "| Recurrent copy correction | Nats per target [95%] |",
            "|---|---:|",
            f"| Original minus recurrent, 16K | {interval(wide['A_minus_D'])} |",
            f"| Static calibration minus recurrent, 16K | {interval(wide['C_minus_D'])} |",
            f"| Static calibration minus recurrent, 4K | {interval(short['C_minus_D'])} |",
            f"| Extra gain over static when going from 4K to 16K | {interval(change)} |",
            "",
            "The [step 8,834 readout](../stable_transfer/README.md) used the same 236 documents "
            f"and a training-side fit for the later checkpoint. Its 16K improvement over static "
            f"calibration was {interval(late_full)} and the extra gain over 4K was {interval(late_edge)}. "
            "Both effects are small. This is a local recurrent state with no persistent memory across blocks.",
            "",
            "The [same-text reference panel](../shared_text/paired-8834.json) has only "
            "16 texts and 15,312 target bytes. Both models received a 3,840-token prefix. "
            f"F2 at step 8,834 scored {values['F2']['bpb']:.5f} bits per byte versus "
            f"{values[ref]['bpb']:.5f} for {ref}. The paired F2 deficit was "
            f"{interval(gap, 'change')} bits per byte. This panel uses different targets "
            "from the training dashboards.",
            "",
            *self.reference_update(through, check),
            "## Interpretation limits",
            "",
            "Intervals use the resampling unit in each linked study. They describe variability "
            "over documents or paired backgrounds on reused panels. They exclude variability "
            "over training seeds and are unadjusted for examining many steps and treatments. "
            "The dense reference is a quality target with a different training history. "
            "There is no inference-cost comparison against it here.",
            "",
            "## Source integrity",
            "",
            f"This page can be rebuilt with standard-library Python using "
            f"`python -BS cycle_four_findings/render.py --through {through}` from "
            "`experiments/icml2027`. The companion [manifest](sources.json) binds all "
            "aggregate inputs. Private document scores stay off the branch.",
        )
        return "\n".join(rows) + "\n"


def generate(through):
    data = Evidence()
    page = data.render(through)
    receipt = dict(
        step=through,
        inputs=data.files,
        page=sha256(page.encode()).hexdigest(),
        renderer=sha256(Path(__file__).read_bytes()).hexdigest(),
        crosscheck=sha256(Path(midcheck.__file__).read_bytes()).hexdigest(),
        scoring={
            n: sha256((BASE / "window_gain" / n).read_bytes()).hexdigest()
            for n in ("__init__.py", "progression.py")
        },
    )
    return page, json.dumps(receipt, sort_keys=True, indent=2, allow_nan=False) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--through", type=int, required=True)
    parser.add_argument("--manifest", action="store_true")
    args = parser.parse_args()
    print(generate(args.through)[int(args.manifest)], end="")
