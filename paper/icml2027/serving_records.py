"""Reconcile paired CPU decoder records and render one anonymous appendix insert."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import median

ROOT = Path(__file__).resolve().parent
INPUTS = ROOT.parents[1] / "experiments/icml2027"
TEX = ROOT / "results/serving.tex"
I, P, N, F = "incremental_time", "prepared_time", "attention_numerics", "aligned_time"
SOURCES = {
    F: "761011dd19bccd85f66be7fab09d2a56c998f665e25441b1cca76c7751065246",
    I: "e93ef081e1e82e503e6e2a5da8e2eb3ed38cb87ab39b5ad20b1e4ebc7e28884a",
    P: "58c3dead749e14e84f32ff9cf9de6101aee6edcbcf06fb507a354bae12c6cf93",
    N: "fbd036bdda22bf7c42765e3e9eb8c7db895ab61b9d4a2e851735045b89ba52d8",
}
VERSION = {
    I: "incremental-time-v1",
    P: "prepared-131k-v1",
    N: "decoder-shapes-v1",
    F: "aligned-131k-v1",
}
PROMPTS = {
    "repeat": "005b9a81009c731b934b0861159b6f7db84669973232cf6eb8e71dcb78fa7bbb",
    "clean": "bd360fa79e4908f3d6fb9a33c9c16da10afcec94c7e0afa2849914c40d255414",
}
CHECKPOINT = "ba1eb7542e93fc1c733c9361c4ef60c10152446636797337b5f8be1c76b33115"
ORDERS = ("ABDC", "BCAD", "CDBA", "DACB")
PREFIX = 130816
LAYERS, BLOCK, ACCEPT = 28, 32, 64


def need(condition):
    if not condition:
        raise ValueError("inconsistent generated CPU decoder record")


def digest(value):
    # Preserve JSON types when comparing integer work and fractional medians.
    return sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def pin(value):
    return type(value) is str and re.fullmatch("[0-9a-f]{64}", value) is not None


def load():
    data = {}
    for name, expected in SOURCES.items():
        raw = (INPUTS / name / "trained-11394.json").read_bytes()
        need(sha256(raw).hexdigest() == expected)
        data[name] = json.loads(raw)
    return data


def fields(obj, **expected):
    need(all(type(obj[k]) is type(v) and obj[k] == v for k, v in expected.items()))


def unit(row, path, fixture="repeat"):
    incremental = path in "BD"
    prefix, n = (65280, 1) if path in "AB" else (PREFIX, 2)
    # K and V, two heads, 48 historical and up to 31 current slots, BF16.
    peak = 2 * LAYERS * 2 * (48 + BLOCK - 1) * 64 * 2
    work = dict(
        lexical_prefix=PREFIX,
        neural_prefix=prefix,
        queries_per_block=n,
        layers=LAYERS,
        blocks=ACCEPT // BLOCK,
        commits=ACCEPT // BLOCK,
        accepted=ACCEPT,
        body_positions_per_layer=ACCEPT if incremental else BLOCK * ACCEPT,
        pointer_positions=BLOCK * ACCEPT,
        vocab_positions=ACCEPT,
        block_kv_bytes=0,
        block_kv_peak_bytes=peak if incremental else 0,
    )
    need(digest(row["work"]) == digest(work))
    w = row["observed"]
    fields(
        w,
        accepted=ACCEPT,
        prefix=prefix,
        lexical=PREFIX,
        active=ACCEPT if fixture == "repeat" else 0,
        prefill_queries=0,
        decode_queries=n * (ACCEPT // BLOCK),
    )
    need(pin(w["signature"]) and math.isfinite(w["posterior_nll"]) and w["posterior_nll"] >= 0)


def durations(ns, full):
    need(
        type(ns) is list
        and len(ns) == (5 if full else 3)
        and all(type(v) is int and 0 < v < 10**13 for v in ns)
    )
    a, b, c, d, e = ns if full else [0, *ns, 0]
    return dict(
        total=sum(ns),
        prefill=a + b,
        through_first=a + b + c,
        decode=c + d,
        **(dict(setup=a, release=e) if full else dict(first=c)),
    )


def timings(record, refs, kind):
    """Rebuild both clocks using the raw order, before computing any ratios."""
    full = kind != I
    if full:
        events = record["trials"]
        orders = ("ABCD", *ORDERS)
    else:
        # The first study kept four warmup witnesses and only measured durations.
        events = record["events"]
        orders = ORDERS
        need(set(refs) == set("ABCD"))
        for k, r in refs.items():
            unit(r, k)
    need(len(events) == len(orders))
    measured = {"cpu": [], "wall": []}
    for trial, order in zip(events, orders, strict=True):
        need([row["path"] for row in trial] == list(order))
        for row in trial:
            k = row["path"]
            if full:
                ref = refs["D" if k in "BD" else "C"]
                want = dict(observed=refs["C"]["observed"], work=ref["work"]) if kind == F else ref
                need(digest(row["observed"]) == digest(want))
            else:
                need(row["witness"] == digest(refs[k]))
        for clock in measured:
            data = {row["path"]: durations(row[clock], full) for row in trial}
            if order != "ABCD":
                measured[clock].append(data)

    result = {}
    for clock, blocks in measured.items():
        need(len(blocks) == 4)
        names = blocks[0]["A"].keys()
        med = {k: {name: median(b[k][name] for b in blocks) for name in names} for k in "ABCD"}
        ratios = {}
        for pair in ("AB", "CD", "AD", "AC", "BD") if full else ("AB", "CD"):
            ratios[pair] = {}
            for name in names:
                values = [b[pair[0]][name] / b[pair[1]][name] for b in blocks]
                ratios[pair][name] = dict(
                    values=values, minimum=min(values), maximum=max(values), median=median(values)
                )
        result[clock] = dict(median_ns=med, ratios=ratios)
    need(digest(result) == digest(record["report"]))
    return result["cpu"]["ratios"]


def scores(s, label, counts):
    logits, greedy, decisions = counts
    fields(
        s,
        targets=ACCEPT,
        different_logits=logits,
        greedy_changes=greedy,
        base_changes=greedy,
        changed_decisions=decisions,
        pointer_support_changes=0,
    )
    need(s["max_logit"] == (0.125 if logits else 0))
    for key in (
        "max_pointer_delta",
        "max_pointer_gate_delta",
        "max_base_tv",
        "max_probability_delta",
        "max_posterior_tv",
        "max_forced_base_delta",
        "max_forced_posterior_delta",
    ):
        x = s[key]
        need(type(x) in (int, float) and math.isfinite(x) and x >= 0 and (x == 0 or logits > 0))
        if "forced" not in key:
            need(x <= 1)
    for name in ("base", "posterior"):
        a, b = (s["means"][path][name] for path in ("native", "incremental"))
        need(
            min(a, b) >= 0
            and math.isfinite(a + b)
            and abs(a - b) <= s[f"max_forced_{name}_delta"] + 1e-12
        )
    if label == "clean":
        need(all(r["base"] == r["posterior"] for r in s["means"].values()))
    if not logits:
        need(s["means"]["native"] == s["means"]["incremental"])


def shapes(initial, study):
    """Confirm the variable-shape control and every first-difference count."""
    ref = initial["numerics"]
    items = study["measurements"]
    need(set(items) == set(ref) == set(PROMPTS))
    expected = {
        # Unequal body steps, logit vectors, greedy choices and whole step records.
        "repeat": ((29, 26, 0, 26), (0, 0, 0, 0), (29, 26, 0, 26), (0, 0, 0, 0)),
        "clean": ((58, 58, 1, 58), (9, 9, 0, 9), (58, 58, 0, 58), (0, 0, 0, 0)),
    }
    axes = ("incremental", "keys", "queries", "both")
    for label, panel in items.items():
        need(set(panel) == set(axes) and set(ref[label]) == {"AB", "CD"})
        scores(ref[label]["AB"], label, (49, 0, 62) if label == "repeat" else (52, 0, 52))
        need(digest(panel["incremental"]["scores"]) == digest(ref[label]["CD"]))
        if label == "repeat":
            for pair, r in ref[label].items():
                for k, path in zip(pair, ("native", "incremental"), strict=True):
                    need(
                        r["means"][path]["posterior"]
                        == initial["observed"][k]["observed"]["posterior_nll"]
                    )
        for axis, (changed, *counts) in zip(axes, expected[label], strict=True):
            row = panel[axis]
            hist = row["first"]
            need(
                all(type(n) is int and 0 < n <= ACCEPT for n in hist.values())
                and sum(hist.values()) == ACCEPT
                and hist["equal"] == ACCEPT - changed
            )
            need(
                all(
                    k == "equal" or re.fullmatch(r"body\.(?:[0-9]|1[0-9]|2[0-7])\.out\.input", k)
                    for k in hist
                )
            )
            need(
                pin(row["intact"])
                and pin(row["candidate"])
                and row["intact"] == panel["both"]["intact"]
                and (row["candidate"] == row["intact"]) == (changed == 0)
            )
            need(digest(row["calls"]) == digest(initial["observed"]["D"]["work"]))
            scores(row["scores"], label, counts)
            need(row["scores"]["means"]["native"] == ref[label]["CD"]["means"]["native"])
    return items


def conversions(left, right):
    payload = right["layout"]
    # The original head repeatedly casts a transposed projection and the active
    # vocabulary slice. The prepared copy includes the padded rows as well.
    bf, fp = 200_603_011, 90_272
    full, active, projection = 248320 * 256, 248070 * 256, 640 * 256
    baseline = bf - full + ACCEPT * active + (ACCEPT - 1) * projection
    fields(
        payload,
        prepared_bf16_values=bf,
        retained_fp32_values=fp,
        source_storage_bytes=4 * (bf + fp),
        additional_storage_bytes=2 * bf + 4 * fp,
        buffer_objects=0,
        parameter_objects=240,
    )
    need(left["setup"] is left["layout"] is None)
    fields(left["forward"], table_casts=ACCEPT, weight_cast_values=baseline)
    fields(right["setup"], table_casts=1, weight_cast_values=bf, other_cast_values=0)
    fields(right["forward"], table_casts=0, weight_cast_values=0)
    for part in (left["forward"], right["setup"], right["forward"]):
        need(all(type(v) is int and v >= 0 for v in part.values()))
    return baseline, bf, payload["additional_storage_bytes"]


def audit(data, kind):
    groups = data[kind]["audit"]
    need(set(groups) == set(PROMPTS))
    sizes = set()
    for label, checks in groups.items():
        need(set(checks) == {"AC", "BD"})
        for pair, a in checks.items():
            native = pair == "AC" or kind == F
            left, right = pair
            unit(a["common"], right, label)
            base = data[I]["observed"][right]
            means = data[I]["numerics"][label]["CD"]["means"]
            obs = a["common"]["observed"]
            need(obs["posterior_nll"] == means["native" if native else "incremental"]["posterior"])
            need(digest(a["common"]["work"]) == digest(base["work"]))
            if label == "repeat":
                need(obs == data[I]["observed"]["C" if native else "D"]["observed"])
            traces = a["traces"]
            need(
                set(traces) == set(pair) == set(a["counts"])
                and pin(traces[left])
                and traces[left] == traces[right]
            )
            if kind == F:
                original = data[P]["audit"][label]["AC"]
                need(
                    traces[left] == original["traces"]["A"]
                    and obs == original["common"]["observed"]
                )
            counts = a["counts"]
            for row in counts.values():
                fields(row, body=base["work"]["body_positions_per_layer"])
            sizes.add(conversions(counts[left], counts[right]))
        need((checks["AC"]["traces"]["A"] == checks["BD"]["traces"]["B"]) == (kind == F))
    if kind == F:
        free = data[kind]["free"]
        need(set(free) == set(PROMPTS))
        for pair in free.values():
            need(set(pair) == {"A", "D"} and digest(pair["A"]) == digest(pair["D"]))
            fields(pair["A"], decisions=ACCEPT, queries=4, cursor=PREFIX + ACCEPT)
            need(pin(pair["A"]["signature"]) and pin(pair["A"]["ids"]))
    need(len(sizes) == 1)
    return sizes.pop()


def evaluate(data):
    need(set(data) == set(SOURCES))
    for key, r in data.items():
        fields(
            r,
            version=VERSION[key],
            step=11394,
            seed=42,
            threads=1,
            checkpoint=CHECKPOINT,
            precision="BF16",
            device="cpu",
            split="generated",
        )
        if key != N:
            fields(r, batch=1)
        need(r["input_commitments" if key == I else "inputs"] == PROMPTS)
        if key != I:
            need(r["parent"] == SOURCES[P if key == F else I])
    need(data[I]["parent"] == "10a56e32c12873bd3352c410c939f0e6f488f5bf7c8a413ef9a3121b471c0a86")
    need(data[F]["prior_shape"] == SOURCES[N])
    clocks = {k: timings(data[k], data[I]["observed"], k) for k in data if k != N}
    outcomes = shapes(data[I], data[N])
    sizes = audit(data, P)
    need(audit(data, F) == sizes)
    return clocks, outcomes, sizes


def render(data):
    clocks, results, (before, after, extra) = evaluate(data)
    saved = ACCEPT - 1
    rows = []

    def row(change, study, pair, casts, shape):
        ratios = clocks[study][pair]
        first = ratios["through_first"]["median"]
        total = ratios["total"]["median"]

        def counts(field):
            if shape is None:
                # The preparation-only comparison directly checks the dense traces.
                return "0/0"
            return "/".join(str(results[k][shape]["scores"][field]) for k in PROMPTS)

        logits, greedy = counts("different_logits"), counts("greedy_changes")
        rows.append(
            f"{change} & {casts} & {first:.3f} & {total:.3f} & {logits} & {greedy} " + r"\\"
        )

    row("Append, cache off", I, "CD", "--", "incremental")
    row("Append", P, "AB", 0, "incremental")
    row("Prepare", P, "AC", saved, None)
    row("Append on replica", P, "CD", 0, "incremental")
    row("Prepare + append", P, "AD", saved, "incremental")
    row("Fixed on replica", F, "CD", 0, "both")
    row("Prepare + fixed", F, "AD", saved, "both")
    fixed = clocks[F]["CD"]["total"]
    table = "\n".join(rows)
    seconds = data[P]["report"]["cpu"]["median_ns"]
    native, prepared = (seconds[k]["total"] / 1e9 for k in "AC")
    keys = results["clean"]["keys"]["scores"]["different_logits"]
    queries = results["clean"]["queries"]["scores"]["different_logits"]
    return rf"""\subsection{{Decoder cost and numerical agreement}}
We replayed trained F2 (step 11,394, seed 42) on one CPU thread
in BF16 at batch one. Timing used one generated 130,816-token
prefix with repeated token IDs, two queries per block and 64
forced decisions. Each timing study ran 20 requests. We excluded
one warmup per path and retained four counterbalanced orders.

\begin{{table}}[!ht]
\caption{{Generated CPU requests. First and Total are median
within-order ratios of reference to modified process time through
the first decision and the full request. Saved gives the number
of vocabulary table casts avoided. Logits and IDs count changed logit
vectors and greedy choices in separate forced checks
(repeated prefix / no lexical hits, 64 each).}}
\label{{tab:serving}}
\centering
\footnotesize
\setlength{{\tabcolsep}}{{2.5pt}}
\begin{{tabular}}{{@{{}}lrrrrr@{{}}}}
\toprule
Change & Saved & First & Total & Logits & IDs \\
\midrule
{table}
\bottomrule
\end{{tabular}}
\end{{table}}

Table~\ref{{tab:serving}} uses a full 32-slot decoder as reference.
The first study disabled the autocast weight cache and did
not count casts. Later timings include setup, prefill and
synchronous release. The reference uses native autocast caching
except in rows marked \emph{{on replica}}, where both paths use
prepared weights. With full decoding, preparation reduced
median CPU time from {native:.3f} to {prepared:.3f} seconds. It reduced
weight conversions from {before:,} to {after:,} values and added
{extra/2**20:.2f} MiB of tensor payload with the source resident.
Peak memory was unmeasured. Preparation preserved the dense
outputs and decisions within each decoder.

Caching keys and values and appending one slot per decision
reduced projected positions per layer
from {ACCEPT*BLOCK:,} to {ACCEPT}. The variable attention shape changed one
greedy choice. Rows sharing a shape reuse the same numerical
check. Restoring only the key or query dimension eliminated
the flip but left {keys} or {queries} unequal logit vectors, respectively,
on the no-hit input. In two runs, restoring both dimensions (\(32\times80\))
matched all {2*ACCEPT} vectors and choices while restoring the full
attention matrix cost.

A separate timing run restored both axes (fixed). On prepared
weights, full to fixed time ratios ranged from {fixed["minimum"]:.3f}
to {fixed["maximum"]:.3f} across orders. All four paths matched the
original dense traces on both forced inputs. With free generation
on the same prefixes, the original and prepared fixed paths also
matched all 64 choices per prefix. These generated inputs
cannot establish general equivalence,
language quality or accelerator speed.
"""


def verify():
    need(TEX.read_text() == render(load()))


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("--render", action="store_true")
    if cli.parse_args().render:
        TEX.write_text(render(load()))
    verify()
