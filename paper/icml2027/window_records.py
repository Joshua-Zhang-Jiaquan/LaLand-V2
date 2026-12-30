"""Reconcile the frozen AR controls and rebuild their one-column appendix."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
SCREENS = REPO / "results/icml2027/screens"
TEX = ROOT / "results/window.tex"
SOURCES = {
    "ar-control-34.json": "a3ce4e4d7e798a77a97d2fa7836caa922fe0c064bf2c4903a182fcfed81b2c0d",
    "ar-control-35.json": "e46496b3ec2f9269e716530f598e28c5e1160a133998cbda9fd23b95cfc59223",
    "attention-34-35.json": "9c523649166828a46a8c05118c688ce27ca52a69da42609e10b38b78433998bc",
    "window-reach.json": "c3c2a958c8300f630e80e620976f08ff2ead74ba124b6c5cdb0af27243a15cba",
    "s34-dense-s42.json": "b618636ea4df94aa8b2a4b90666a9bebd2e9322bea170e8bd3319fbc4f0eb9b1",
    "s35-window-s42.json": "57c654b49fa4d6555252583ed0d720dee5472b0a4cbebbba8643b45e18bbc652",
}
NAMES = {"29": "Lexical", "30": "Lexical + cell", "34": "Dense", "35": "Window"}


def need(ok):
    if not ok:
        raise ValueError("inconsistent autoregressive control evidence")


def load():
    raw = {k: (SCREENS / k).read_bytes() for k in SOURCES}
    need(all(sha256(raw[k]).hexdigest() == v for k, v in SOURCES.items()))
    sys.path.insert(0, str(REPO / "experiments/icml2027"))
    try:
        from attention_account import account
        from control_panel import verify as panel
        from window_review.certificate import certificate

        for name in ("ar-control-34.json", "ar-control-35.json"):
            panel.verify(raw[name], SCREENS, SOURCES[name])
        name = "attention-34-35.json"
        account.verify(raw[name], SCREENS, sha256=SOURCES[name])
        data = {k: json.loads(v) for k, v in raw.items()}
        need(data["window-reach.json"] == certificate())
        return data
    finally:
        sys.path.pop(0)


def calls(data, runs, slot, key, per_layer):
    record = data["attention-34-35.json"][key]
    attention = record["attention"]
    endpoint = data[runs[slot]["arm"] + ".json"]
    need(
        record["report_sha256"] == runs[slot]["report"]
        and record["execution_sha256"] == endpoint["profiles"][0]["replay"]["execution_sha256"]
        and record["measured_positions_per_second"] == runs[slot]["profile_positions_per_second"]
        and attention["layers"] == 28
        and attention["backend"] == "cuDNN"
    )
    keep = endpoint["recipe"]["policy"][0]
    need(keep == attention["keep_layers"])
    expected = {"forward": 28, "backward": 28, "backward_grad_enabled": 28 - keep}
    counts = {p: 8 * per_layer * layers for p, layers in expected.items()}
    need(
        counts == {p: v["calls"] for p, v in attention["phases"].items()}
        and sum(counts.values()) == attention["total"]["calls"]
    )
    return sum(counts.values())


def render(data):
    dense, window = (data[f"ar-control-{i}.json"] for i in (34, 35))
    runs = window["runs"]
    need(
        set(runs) == set(NAMES)
        and dense["runs"] == {k: runs[k] for k in ("29", "30", "34")}
        and window["exploratory"] is True
        and window["bootstrap"]["draws"] == 10000
        and window["positions"] == 268435456
        and window["seed"] == 42
        and window["step"] == 512
    )
    for slot in ("34", "35"):
        run = runs[slot]
        endpoint = data[run["arm"] + ".json"]
        dev = endpoint["intervals"][-1]["development"]
        answers = dev["linked"]["overall"]
        need(
            run["report"] == SOURCES[run["arm"] + ".json"]
            and run["long_nll"] == dev["causal"]
            and (answers["queries"], answers["documents"], answers["tokens"]) == (512, 32, 1999)
            and run["exact"] == answers["learned"]["exact"]
            and run["linked_nll"] == answers["learned"]["causal_nll"]
        )
    rows = []
    for slot, name in NAMES.items():
        run = runs[slot]
        count = 512 * run["exact"]
        need(count == int(count) and 0 <= count <= 512 and (count == 0) == (slot in ("34", "35")))
        rows.append(
            rf"{name} & {run['long_nll']:.4f} & {run['linked_nll']:.4f} & {int(count)} & {run['profile_positions_per_second']:,.0f} \\"
        )
    table = "\n".join(rows)
    effect = window["contrasts"]["35-34"]["long_nll"]
    delta = effect["estimate"]
    lo, hi = effect["ci95"]
    need(
        lo <= delta <= hi < 0
        and abs(delta - runs["35"]["long_nll"] + runs["34"]["long_nll"]) < 1e-10
        and runs["35"]["long_nll"] == min(r["long_nll"] for r in runs.values())
    )
    reach = data["window-reach.json"]
    cap = 1 + reach["layers"] * (reach["window"] - 1)
    n = 524288
    slots = n // 256 - 3
    gaps = [n - 52 - 128 * ((2 * i + 1) * slots // 20) for i in range(10)]
    need(
        reach["scope"] == "geometry_only"
        and reach["window"] == 1024
        and cap == reach["max_previous_ids"] == 28645
        and cap - 9 == reach["last_reachable_gap"]
        and min(gaps) > 262144
        and reach["spans"][str(n)]["development_net_ceiling_per_language"] == 0
    )
    a = calls(data, runs, "34", "dense", 1)
    b = calls(data, runs, "35", "window", reach["checks"]["packed"]["calls_per_layer"])
    need((a, b) == (576, 39936))
    limit = f"{cap:,}".replace(",", "{,}")
    return rf"""\subsection{{Autoregressive attention controls}}
We compared four approximately 200M-parameter models after
512 updates on {window['positions']:,} positions at seed 42.
The lexical models use a flat stack, with either no state updates
or two tied updates. This exploratory comparison was specified
after observing the dense result.

\begin{{table}}[!ht]
\caption{{Autoregressive development results. Text and linked
give causal loss in nats per token on the final 256 tokens of
16K sequences and on 1,999 linked answer tokens, respectively.
Exact counts correct answers on 512 queries in 32 documents.
Rate gives training positions per second across eight H100s
on updates 21--120.}}
\label{{tab:window}}
\centering
\footnotesize
\setlength{{\tabcolsep}}{{3pt}}
\begin{{tabular}}{{@{{}}lrrrr@{{}}}}
\toprule
Model & Text & Linked & Exact & Rate \\
\midrule
{table}
\bottomrule
\end{{tabular}}
\end{{table}}

The window model had the lowest text loss in Table~\ref{{tab:window}}.
Its difference from dense was \({delta:.4f}\) nats per token
(95\% interval \([{lo:.4f}, {hi:.4f}]\), 10,000 paired document
resamples within domain). Both controls missed every linked answer.
The interval excludes variation across training seeds.

At update two, the window model issued {b:,} fused cuDNN attention
calls across the eight devices and dense issued {a:,}, including
backward and recomputation. The models recomputed 22 and 16 layers,
respectively. Operator counts alone cannot attribute the rate
difference to kernel time.

\paragraph{{Structural reach.}}
Each 1,024-token window includes the current token. A layer can
extend the range by at most 1,023 positions. With the
autoregressive shift, a prediction can depend on at most
\(1+28\times 1{{,}}023={limit}\) preceding tokens.
This covers 16K in principle. At {n:,} positions all edited tokens
in the single-key development probes lie over 262,144 positions
before the first answer. With fixed weights, positions, grouping
and finite deterministic evaluation, both prompts give identical
first logits and hence identical greedy continuations. Intact
minus removed exact recovery must be zero even if both answers
are correct. This bound follows from the architecture and probe
placement. It leaves actual use of reachable tokens unresolved.
"""


def verify():
    need(TEX.read_text() == render(load()))


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("--render", action="store_true")
    if cli.parse_args().render:
        TEX.write_text(render(load()))
    verify()
