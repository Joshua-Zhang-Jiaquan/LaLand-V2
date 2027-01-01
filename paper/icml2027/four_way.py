"""Reconstruct language loss and revision counts from the same verified endpoints."""
from pathlib import Path
import json
import hashlib

import endpoint_records as stage

ROOT = Path(__file__).resolve().parent
THROUGH = 11650
PIN = "fca090561edb688590272cd4eb6374c35602eda4eb58af1d8e8482a12f3f556a"


def records():
    payload = (ROOT / "endpoints.json").read_bytes()
    stage.need(hashlib.sha256(payload).hexdigest() == PIN)
    return stage.load(THROUGH, json.loads(payload))


def render(data):
    step, _, documents = data
    result = stage.report(data)[step]
    panel = documents[stage.files(step)[0]]["results"]
    controls = panel["injected"]["arms"]
    duration = result["credited_hours"]
    full = panel["ordinary"]["metrics"]["nll"]
    packed = panel["constructed"]["metrics"]["nll"]
    rows = []
    for arm in stage.ARMS:
        record = controls[arm]["all"]
        gain = packed[arm + "_gain"]
        lo, hi = gain["ci95"]
        rows.append(
            f"{arm} & {full[arm + '_full']['mean']:.4f} & "
            rf"\({gain['mean']:+.3f}\,[{lo:+.3f},\!{hi:+.3f}]\) & "
            f"{record['latest']}/{record['stale']}" + r" \\"
        )
    positions = duration["positions"]
    stage.need(positions == stage.b.positions(step))
    nll = full["F2_vs_F1_full"]["mean"]
    gap = min(x["all"]["min_gap"] for x in controls.values())
    same = duration["effects"]["same"]["relative"]
    clock = ""
    if duration["bracketed"]:
        r = duration["effects"]["interpolated"]["relative"]
        lo, hi = r["ci95"]
        clock = rf"""At {duration['budget']:.1f} retained optimizer H100-hours per model,
the interpolated reduction was \({100*r['mean']:+.3f}\%\)
(\(95\%\) interval \([{100*lo:+.3f},{100*hi:+.3f}]\%\)).
"""
        if duration["caution"]:
            clock += "This interpolation is sensitive to its bracket.\n"
    else:
        clock = "The saved cost ranges did not overlap.\n"
    applied = {a: (v["all"]["exact"], v["all"]["removed"]) for a, v in controls.items()}
    control = (
        "All four recalled each planted value. None reproduced the value after removal."
        if set(applied.values()) == {(40, 0)}
        else "Correct answers before and after removal were "
        + ", ".join(f"{a} {x}/{y}" for a, (x, y) in applied.items()) + "."
    )
    body = "\n".join(rows)
    width = stage.curve.ORDER[step]
    return rf"""\subsection{{Does the reader benefit from more history?}}
\label{{sec:paired-history}}
We compared one and two queries of the same memory in four
separately trained 200M models (Appendix~\ref{{app:cycle-four}}).
The second query adjusts content and pointer scores without
repeating the state transition. F uses a flat state and H uses
a hierarchy. All runs used seed 42 and the same data order.

\begin{{table}}[!ht]
\caption{{At {positions/10**9:.3f}B positions per model, 16K loss is mean
NLL on 256 ordinary texts. History gain is 4K minus {width//1000}K
loss on 40 packed histories with identical suffixes. Both
use nats per target. Brackets are paired 95\% intervals.
Edit gives current and stale answers on 40 separate probes.}}
\label{{tab:paired-history}}
\centering
\small
\setlength{{\tabcolsep}}{{2.4pt}}
\begin{{tabular}}{{@{{}}lrrr@{{}}}}
\toprule
Model & 16K loss & History gain & Edit \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table}}

At equal exposure, F1 minus F2 loss was
\({nll:+.5f}\) nats on ordinary text, a relative
reduction of \({100*same['mean']:+.3f}\%\).
{clock}The cost comparison uses saved checkpoints
(Table~\ref{{tab:endpoint}}). It excludes inference time.
On the separate retrieval task, the shortest original
gap was {gap:,} positions. {control}

On 16 shared 4K texts, F2 scored {result["shared"]["mean"]:.3f}
bits per target byte and Qwen3.5-4B scored
{result["reference"]["mean"]:.3f}. These values average loss per
UTF-8 byte over four domains. Training exposure and model
size differ. This comparison quantifies the remaining gap
without isolating an architectural effect.
"""


if __name__ == "__main__":
    print(render(records()), end="")
