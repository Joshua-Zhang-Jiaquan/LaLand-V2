"""Reconstruct language loss and revision counts from the same verified endpoints."""
from pathlib import Path
import json
import hashlib

import endpoint_records as stage

ROOT = Path(__file__).resolve().parent
THROUGH = 11778
PIN = "762a60e39b6ef1f544640bb1b934f38e8a481d1d36bebc23cef93f415f26542d"

HISTORICAL = {
    "literal_control/audit.json": "94c3c042390ad60187b9352852767b7f720cf569e1529062553cd3f9b8cfcc93",
    "window_gain/evidence/windows-11770.json": "0fcc504378a5f78e7cbe9026dab3bf2902cca61b0fb642828146a6b90b3243ac",
}


def lookup_archives():
    inputs = {}
    for path, pin in HISTORICAL.items():
        blob = (stage.BASE / path).read_bytes()
        stage.need(hashlib.sha256(blob).hexdigest() == pin)
        inputs[path] = json.loads(blob)
    return inputs


def revision_distance(data, inputs):
    step, pins, documents = data
    reference = "window_gain/evidence/windows-11770.json"
    final = stage.files(step)[0]
    audit = inputs["literal_control/audit.json"]
    stage.need(step == 11778 and audit["split"] == "development")
    stage.need(audit["windows"] == {"11770": HISTORICAL[reference], "11778": pins[final]})
    width = stage.curve.ORDER[step]
    arms = documents[final]["results"]["injected"]
    profile = inputs[reference]["results"]["injected"]
    stage.need(arms["cap"] == profile["cap"] == width == 524288)
    stage.need(arms["cases"] == profile["cases"])
    # The query is eight tokens before the 32-token answer block.
    query = width - 32 - 8
    starts = [128 * ((2 * k + 1) * (width // 256 - 3) // 20) for k in range(10)]
    original = [query - start - 12 for start in starts]
    revision = query - (width - 32 - 128 + 12)
    other = query - (width - 32 - 256 + 12)
    stage.need(audit["distances"] == dict(
        original=[min(original), max(original)], latest=revision, unrelated=other))
    for record in (arms, profile):
        for arm in stage.ARMS:
            row = record["arms"][arm]["all"]
            stage.need(row["min_gap"] == min(original) and row["n"] == 40)
    for level, count in (("all", 40), ("english", 20), ("chinese", 20)):
        for view in ("4096", "524288"):
            observed = audit["scores"][view][level]
            n = count if view == "524288" else 0
            expected = dict(exact=n, latest=count, net=n, removed=0, stale=0,
                            unrelated=count, skip_exact=count-n, skip_latest=0,
                            skip_removed=count, skip_unrelated=0)
            stage.need(json.dumps(observed, sort_keys=True) == json.dumps(expected, sort_keys=True))
    return revision


def records():
    payload = (ROOT / "endpoints.json").read_bytes()
    stage.need(hashlib.sha256(payload).hexdigest() == PIN)
    return stage.load(THROUGH, json.loads(payload))


def render(data):
    step, _, documents = data
    result = stage.report(data)[step]
    revision = revision_distance(data, lookup_archives())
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
\caption{{At {positions/10**9:g}B positions per model, 16K loss is mean
NLL on 256 ordinary texts. History gain is 4K minus {width//1000}K
loss on 40 packed histories with identical suffixes. Both
use nats per target. Brackets are paired 95\% intervals.
Edit counts current and stale answers on 40 probes. Other errors are omitted.}}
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
Only {revision} tokens separate each revision from the query.
A rule that copies four tokens after the last exact match
of the eight-token key solved all 40 revisions using 4K.
It abstained on every original in that view and solved all
40 originals with the complete history.

On 16 shared 4K texts, F2 scored {result["shared"]["mean"]:.3f}
bits per target byte and Qwen3.5-4B scored
{result["reference"]["mean"]:.3f}. These values average loss per
UTF-8 byte over four domains. Training exposure and model
size differ. This comparison quantifies the remaining gap
without isolating an architectural effect.
"""


if __name__ == "__main__":
    print(render(records()), end="")
