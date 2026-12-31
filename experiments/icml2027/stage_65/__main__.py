"""Rebuild all displayed numbers from the public aggregate files."""

from . import load, ARMS


def effect(row):
    a, b = row["ci95"]
    return f'{row["mean"]:+.5f} [{a:+.5f}, {b:+.5f}]'


def render(w, t, g):
    v = w["results"]
    ordinary = v["ordinary"]["metrics"]["nll"]
    constructed = v["constructed"]["metrics"]["nll"]
    print("# What did the 65K stage teach the four readers?\n")
    print(
        "The four models finished step 10,882 with 6,778,774,528 training positions each. "
        "Every comparison uses seed 42 and the same data order. "
        "The panels below have different populations and units. "
        "Brackets show paired 95% intervals over examples within domains.\n"
    )
    print("## Ordinary prediction improved at both lengths\n")
    print(
        "Each reader processed another 2,147,483,648 positions after step 8,834. "
        "Progress means earlier minus later NLL in nats per target. "
        "Context gain subtracts the 16K loss from the 4K loss. "
        "A positive change in gain means the longer input improved more. "
        "All scores use the same 256 terminal tokens of 256 reused development documents.\n"
    )
    print(
        "| Reader | Final 16K NLL | 4K progress | 16K progress | Gain change | Final context gain |"
    )
    print("|---|---:|---:|---:|---|---|")
    cells = t["results"]["metric"]["nll"]["all"]
    for a in ARMS:
        d = cells[a]
        print(
            f'| {a} | {d["final_long"]["mean"]:.5f} | {d["progress_short"]["mean"]:.5f} | '
            f'{d["progress_long"]["mean"]:.5f} | {effect(d["change"])} | {effect(d["final_context"])} |'
        )
    print(
        f'\nF2’s final advantage over F1 is {effect(ordinary["F2_vs_F1_full"])} nats. '
        f'The change in context gain for F2 relative to F1 is {effect(cells["F2_vs_F1"]["change"])}. '
        "Every reader improved more at 16K, yet each final context interval spans zero. "
        "The additional exposure and the learning rate schedule changed together.\n"
    )
    print(
        "[Changes and sensitivity checks](../retained_context/evidence/step-10882.json) · "
        "[Cost at equal optimizer time](../cost_language/TABLES.md)\n"
    )
    print("## Injected answers and natural continuations differ\n")
    print(
        "On 40 constructed histories, the full input covers 65,536 tokens. "
        "The gain is 4K NLL minus full NLL on the same targets. "
        "The retrieval columns concern separate interventions on the backgrounds. "
        "Latest and stale count predictions after a revision. Removed counts exact answers after deleting the evidence.\n"
    )
    print(
        "| Reader | Full NLL | Gain vs 4K | Intact exact | Removed | Latest | Stale | Unrelated key |"
    )
    print("|---|---:|---|---:|---:|---:|---:|---:|")
    for a in ARMS:
        r = v["injected"]["arms"][a]["all"]
        print(
            f'| {a} | {constructed[a+"_full"]["mean"]:.5f} | {effect(constructed[a+"_gain"])} | '
            + " | ".join(
                f"{r[k]}/40"
                for k in ("exact", "removed", "latest", "stale", "unrelated")
            )
            + " |"
        )
    print(
        f'\nF2 led F1 by {effect(constructed["F2_vs_F1_full"])} on the full input. '
        "Each reader nonetheless assigned the continuation lower average probability with the full input than with the 4K crop. "
        "The 40 histories can contain unrelated segments. The nearest injected evidence is only "
        f'{v["injected"]["arms"]["F2"]["all"]["min_gap"]:,} positions away. '
        "The retrieval check alone cannot establish a gain from distant history.\n"
    )
    print(
        "[Window results](../window_gain/evidence/windows-10882.json) · "
        "[All eight admission checks](../gate_margins/DECISIONS.md)\n"
    )
    print("## The 4K reference gap remains large\n")
    print(
        "The reference comparison reuses 16 documents, four per domain, with 3,840 prefix tokens and 256 targets each. "
        "It reports bits per UTF-8 target byte. Lower values are better. "
        "Both cache policies apply the same continuation rule to each model.\n"
    )
    print(
        "| Model | Native | Fixed half copy | Online posterior | Native gap vs Qwen | Qwen wins |"
    )
    print("|---|---:|---:|---:|---|---:|")

    def cells_line(row):
        return " | ".join(
            f'{row[k]["mean"]:.6f}' for k in ("base", "fixed", "posterior")
        )

    print(f'| Qwen3.5-4B | {cells_line(g["qwen"])} | Reference | — |')
    for a in ARMS:
        d = g["readers"][a]
        v = d["gap"]["base"]
        print(f'| {a} | {cells_line(d["native"])} | {effect(v)} | {v["positive"]}/16 |')
    print(
        f'\nNative F1 minus F2 is {effect(g["differences"]["F1_minus_F2"]["native"]["base"])} bits per byte. '
        "This small panel does not resolve a difference between the two flat readers. "
        "The fixed copy rule worsens the reference score, which contributes to its narrower gap.\n"
    )
    print(
        "[All matched text results](../shared_stages/evidence/all-10882.json) · "
        "[Protocol](../shared_stages/DESIGN.md)"
    )


if __name__ == "__main__":
    render(*load())
