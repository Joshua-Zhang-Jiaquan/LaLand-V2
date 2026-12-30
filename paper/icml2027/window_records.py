"""Reconcile the frozen AR controls and rebuild their one-column appendix."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
SCREENS = REPO / "results/icml2027/screens"
TEX = ROOT / "results/window.tex"
TIMING = "qualification/query-timing.json"
SOURCES = {
    "ar-control-34.json": "a3ce4e4d7e798a77a97d2fa7836caa922fe0c064bf2c4903a182fcfed81b2c0d",
    "ar-control-35.json": "e46496b3ec2f9269e716530f598e28c5e1160a133998cbda9fd23b95cfc59223",
    "ar-control-36.json": "34b6e61ef3dcd73f6437ca196757967a94126aeb5debda229bc3b5309495d66d",
    "attention-34-35.json": "9c523649166828a46a8c05118c688ce27ca52a69da42609e10b38b78433998bc",
    "window-reach.json": "c3c2a958c8300f630e80e620976f08ff2ead74ba124b6c5cdb0af27243a15cba",
    "s34-dense-s42.json": "b618636ea4df94aa8b2a4b90666a9bebd2e9322bea170e8bd3319fbc4f0eb9b1",
    "s35-window-s42.json": "57c654b49fa4d6555252583ed0d720dee5472b0a4cbebbba8643b45e18bbc652",
    "s36-linear-s42.json": "ad4c3bc9fbb8d11b5d474b5bed24127a7c5f80edef00934bbfe3e5d92df2d9c3",
    TIMING: "c32a8c1fce2cd1156e3364275d10bea2fc77f3393e90281d012cd7c56828f3d5",
}
# Source checks are separate from the evidence inventory. The reach certificate
# already covers controls/network.py, controls/config.py and evaluation/controls.py.
QUERY_CODE = {
    "query_timing/check.py": "a0c96f0a95a3ff621f6830a745797eecbbd59e73c4f5b203ab7fac091ac38570",
    "controls/sparse.py": "0309aaf53c04ed4e12d2533133611609b549722ceec4d0200ccfc8191856d080",
    "architecture/archive.py": "31709fbf1002604cc35416c2f3668414a727a48faa81d215f09e1f6c455b97e6",
}
NAMES = {"29": "Lexical", "30": "Lexical + cell", "34": "Dense", "35": "Window", "36": "Linear"}


def need(ok):
    if not ok:
        raise ValueError("inconsistent autoregressive control evidence")


def append_control(slot, *, report_sha256, panel_sha256):
    """Register two independently reviewed files. load() validates both before use."""
    need(type(slot) is int and slot in (37, 38) and str(slot) not in NAMES)
    family = {37: "sparse", 38: "hybrid"}[slot]
    pins = {f"s{slot}-{family}-s42.json": report_sha256, f"ar-control-{slot}.json": panel_sha256}
    need(all(type(v) is str and re.fullmatch("[0-9a-f]{64}", v) for v in pins.values()))
    need(len(set(pins.values()) - set(SOURCES.values())) == 2 and SOURCES.keys().isdisjoint(pins))
    SOURCES.update(pins)
    NAMES[str(slot)] = family.title()


append_control(
    37,
    report_sha256="eebdfce1e8c2a02211559205df500b44f9cafa0b1c604384a30b008567856a78",
    panel_sha256="1fb1f5680fab842b216b4dcec08297979a688b6f7e47058fe358e07d9a046c6f",
)
append_control(
    38,
    report_sha256="f6dbea25eda96665daf241c3af9228a9fa6c5111662e33b7e408bbfc12a47aac",
    panel_sha256="0fbde19b6f09838dcaa3af7b16fca601a5b4386277f90d7fe605d4e889528b28",
)
# Add append_control(...) calls here only after review of both named files.


def check_timing(timing):
    z = 16384 - 32
    fields = {
        "first_route_unchanged",
        "first_logits_changed",
        "same_logits_when_attention_muted",
        "second_route_follows_key",
        "earlier_edit_changes_first_route",
    }
    need(set(timing) == {"sparse", "hybrid", "aligned_16k_query_spans"})
    need(timing["aligned_16k_query_spans"] == [[z - 48, z - 32], [z - 16, z]])
    for family in ("sparse", "hybrid"):
        need(set(timing[family]) == fields and all(timing[family][k] is True for k in fields))


def load():
    raw = {k: ((SCREENS.parent if k == TIMING else SCREENS) / k).read_bytes() for k in SOURCES}
    need(all(sha256(raw[k]).hexdigest() == v for k, v in SOURCES.items()))
    code = REPO / "experiments/icml2027"
    need(all(sha256((code / k).read_bytes()).hexdigest() == v for k, v in QUERY_CODE.items()))
    sys.path.insert(0, str(code))
    try:
        from attention_account import account
        from control_panel import verify as panel
        from window_review.certificate import certificate

        for slot in NAMES.keys() - {"29", "30"}:
            name = f"ar-control-{slot}.json"
            need(json.loads(raw[name])["control"] == int(slot))
            panel.verify(raw[name], SCREENS, SOURCES[name])
        name = "attention-34-35.json"
        account.verify(raw[name], SCREENS, sha256=SOURCES[name])
        data = {k: json.loads(v) for k, v in raw.items()}
        need(data["window-reach.json"] == certificate())
        check_timing(data[TIMING])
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


def combined_runs(data):
    dense = data["ar-control-34.json"]["runs"]
    need(set(dense) == {"29", "30", "34"})
    runs = dict(dense)
    for slot in NAMES.keys() - {"29", "30"}:
        panel = data[f"ar-control-{slot}.json"]
        need(
            panel["control"] == int(slot)
            and panel["exploratory"] is True
            and panel["bootstrap"]["draws"] == 10000
            and panel["positions"] == 268435456
            and panel["seed"] == 42
            and panel["step"] == 512
            and set(panel["runs"]) == set(dense) | {slot}
            and all(panel["runs"][k] == v for k, v in dense.items())
        )
        run = runs[slot] = panel["runs"][slot]
        family = NAMES[slot].lower()
        arm = f"s{slot}-{family}-s42"
        endpoint = data[arm + ".json"]
        dev = endpoint["intervals"][-1]["development"]
        answers = dev["linked"]["overall"]
        need(
            run["arm"] == endpoint["recipe"]["id"] == arm
            and dev["family"] == family
            and run["report"] == SOURCES[arm + ".json"]
            and run["checkpoint"] == endpoint["checkpoint"]
            and run["profile_positions_per_second"]
            == endpoint["profiles"][0]["profile"]["training_throughput"]
            and run["long_nll"] == dev["causal"]
            and (answers["queries"], answers["documents"], answers["tokens"]) == (512, 32, 1999)
            and run["exact"] == answers["learned"]["exact"]
            and run["linked_nll"] == answers["learned"]["causal_nll"]
        )
    need(len({r["checkpoint"] for r in runs.values()}) == len(NAMES))
    return runs


def paired(panel, left, right, metric):
    item = panel["contrasts"][left + "-" + right][metric]
    x = item["estimate"]
    lo, hi = item["ci95"]
    need(
        lo <= x <= hi
        and math.isclose(
            x,
            panel["runs"][left][metric] - panel["runs"][right][metric],
            rel_tol=0,
            abs_tol=1e-10,
        )
    )
    return x, lo, hi


def render(data):
    check_timing(data[TIMING])
    runs = combined_runs(data)
    window, linear = (data[f"ar-control-{i}.json"] for i in (35, 36))
    rows = []
    for slot, name in sorted(NAMES.items()):
        run = runs[slot]
        count = 512 * run["exact"]
        need(count == int(count) and 0 <= count <= 512)
        if slot in ("34", "35", "36"):
            need(count == 0)
        if slot in ("29", "30"):
            need(count > 0)
        rows.append(
            rf"{name} & {run['long_nll']:.4f} & {run['linked_nll']:.4f} & {int(count)} & {run['profile_positions_per_second']:,.0f} \\"
        )
    table = "\n".join(rows)
    delta, lo, hi = paired(window, "35", "34", "long_nll")
    need(
        hi < 0
        and all(runs["35"]["long_nll"] < runs[k]["long_nll"] for k in ("29", "30", "34", "36"))
    )
    loss, ll, lh = paired(linear, "30", "36", "long_nll")
    shift, sl, sh = paired(linear, "30", "36", "context_benefit")
    ratio = runs["30"]["profile_positions_per_second"] / runs["36"]["profile_positions_per_second"]
    need(
        lh < 0
        and sl < 0 < sh
        and 0 < ratio == linear["contrasts"]["30-36"]["profile_rate_ratio"] < 1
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
Each model has about 200M parameters. We compared them after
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

In Table~\ref{{tab:window}}, the window model had lower text loss
than the dense, linear and two lexical models.
Its difference from dense was \({delta:.4f}\) nats per token
(95\% interval \([{lo:.4f}, {hi:.4f}]\), 10,000 paired document
resamples within domain). Dense, window and linear attention each
missed every linked answer.
The interval excludes variation across training seeds.

Relative to linear attention, the lexical reader with a state cell
changed 16K loss by \({loss:.4f}\;[{ll:.4f},{lh:.4f}]\) nats per token
and processed {100*(1-ratio):.2f}\% fewer positions per second.
Its change in 4K minus 16K loss was
\({shift:.4f}\;[{sl:.4f},{sh:.4f}]\). The interval leaves open which
model benefited more from extra context. The models differ in both
retrieval and architecture.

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

\paragraph{{When the selector sees the key.}}
In the sparse and hybrid controls, the first answer token at a block
boundary \(z\) uses the state at \(z-1\). Its selector queries the
page \([z-48,z-32)\). The final eight key IDs enter the next
selection through \([z-16,z)\). In a generated CPU example with
constructed weights (\texttt{{query-timing.json}}), changing the
key left the first page choices fixed and changed the first logits
in both controls. The next selection followed the edited key.
This example illustrates selection timing. It provides no estimate
of retrieval accuracy with trained weights.
"""


def verify():
    need(TEX.read_text() == render(load()))


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("--render", action="store_true")
    if cli.parse_args().render:
        TEX.write_text(render(load()))
    verify()
