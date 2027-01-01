"""Rebuild the final F2 sparse-index appendix from two public development aggregates.

The pins authenticate the resampling output. The aggregates permit reconstruction
of differences and bands, but contain no individual observations to resample.
"""

from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / "experiments/icml2027"
TEX = HERE / "results/index_final.tex"
SHORT = "short_endpoint/trained-11778.json"
COPY = "copy_path/trained-11778.json"
SOURCES = {
    SHORT: "6f61ff6cc9ba85143cf30bb63c13df01642e31c53b6d2bff967773f0216498b0",
    COPY: "7a389cbb4ad5d81ad0f28232e93bcc671b04c53e7641a634f60b8f01d539769b",
}

# Contrast, control level, table label, observed positive and negative pair counts.
INDEX = (
    ("native_long", "long.native", "524K neural alone", 20, 0),
    ("same_index", "long.full", "524K neural with full index", 16, 4),
    ("local", "short.local", "4K neural with 4K index", 4, 16),
    ("distance", "short.buffer", "4K neural with recent index", 7, 12),
    ("exchange", "short.exchange", "4K neural with exchanged index", 7, 12),
)
TRACK = (
    ("near", "near", "4K index", 10, 10),
    ("full", "full", "Full index (A)", 16, 4),
    ("local", "local", "Track within 4K", 7, 13),
    ("fixed", "fixed", "No carry", 7, 13),
    ("scalar", "scalar", "Unkeyed carry", 13, 3),
    ("buffer", "buffer", "Track recent positions", 8, 11),
    ("exchange", "exchange", "Track with exchanged opening", 9, 10),
)


def need(condition):
    if not condition:
        raise ValueError("inconsistent final index evidence")


def load():
    data = {}
    for path, pin in SOURCES.items():
        raw = (ROOT / path).read_bytes()
        need(sha256(raw).hexdigest() == pin)
        data[path] = json.loads(raw)
    return data


def close(a, b):
    need(type(a) is float and isfinite(a) and abs(a - b) < 1e-12)


def same_decision(actual, **expected):
    # JSON distinguishes false from the number zero.
    need(json.dumps(actual, sort_keys=True) == json.dumps(expected, sort_keys=True))


def scope(a, b):
    for d in (a, b):
        need(d["split"] == "development" and d["population"] == "constructed"
             and d["select"] is False and d["arm"] == "F2" and d["seed"] == 42
             and d["step"] == 11778 and d["pairs"] == 20 and d["targets"] == 40 * 256)
    need(a["version"] == "short-endpoint-v1" and b["version"] == "copy-path-v1"
         and a["precision"] == "cpu-bf16" and a["positions"] == 10**10
         and b["parent"] == SOURCES[SHORT] and a["archive"] == b["archive"]
         and a["evidence"] == b["source"] and a["numpy"] == b["numpy"])
    need(b["width"] == 524288 and a["geometry"] == dict(
        width=524288, local=4096, targets=256, exchange=258048,
        buffer=266240, minimum_distance=265985))
    need(a["results"]["bootstrap"] == dict(
        pairs=20, per_group=10, groups=["english", "chinese"], draws=10000,
        generator="PCG64", seed=42, band="within slot, max absolute centered error"))
    need(b["bootstrap"] == dict(clusters=20, per_language=10, draws=10000, seed=42))


def means(row):
    m, domain = row["mean"], row["by_domain"]
    lo, hi = row["ci95"]
    need(set(domain) == {"english", "chinese"} and type(m) is float
         and all(type(v) is float and isfinite(v) for v in [lo, hi, *domain.values()])
         and lo <= m <= hi)
    close(m, sum(domain.values()) / 2)
    return m, domain["english"], domain["chinese"]


def panel(groups, tracking):
    if tracking:
        levels, target, controls = "levels", "keyed", TRACK
        signs, radius = ("better", "worse"), 0.2077996158167391
    else:
        levels, target, controls = "paths", "short.full", INDEX
        signs, radius = ("positive", "negative"), 0.19600696150066202
    g = groups["all"]
    close(g["radius"], radius)
    scores = g[levels]
    for k, score in scores.items():
        values = means(score)
        need(min(values) > 0)
        first, later = (means(groups[s][levels][k]) for s in ("first", "later"))
        for m, x, y in zip(values, first, later):
            close(m, (x + 31*y)/32)
    need(set(g["contrasts"]) == {k for k, *_ in controls})
    rows, passed = [], []
    for key, control, name, pos, neg in controls:
        row = g["contrasts"][key]
        counts = [row[k] for k in (*signs, "tied")]
        need(all(type(x) is int for x in counts) and counts == [pos, neg, 20-pos-neg])
        for d, c, t in zip(means(row), means(scores[control]), means(scores[target])):
            close(d, c - t)
        gain = scores[control]["mean"] - scores[target]["mean"]
        left, right = row["band95"]
        close(left, gain - radius)
        close(right, gain + radius)
        if left > 0:
            passed.append(key)
        label = "B" if tracking else "A"
        rows.append(rf"{label} & {name} & {scores[control]['mean']:.5f} & "
                    rf"\({gain:+.6f}\) & \([{left:+.5f}, {right:+.5f}]\) & "
                    rf"{pos}/{neg}/{counts[2]} \\")
    return "\n".join(rows), set(passed)


def render(data):
    a, b = data[SHORT], data[COPY]
    scope(a, b)
    r = a["results"]
    short, track = r["outcomes"], b["results"]
    for slot in ("all", "first", "later"):
        for ref, key in (("short.local", "near"), ("short.full", "full")):
            need(short[slot]["paths"][ref] == track[slot]["levels"][key])
    for name in ("short", "long"):
        close(r["native"][name]["cpu"], short["all"]["paths"][name + ".native"]["mean"])
    rows_a, x = panel(short, False)
    rows_b, y = panel(track, True)
    need(x == {"native_long"} and not y)
    same_decision(r["criteria"], positive_lower_band=sorted(x), all_five=len(x) == 5,
                  useful_beyond_262k={"distance", "exchange"} <= x)
    same_decision(b["criteria"], positive_lower=sorted(y), all_seven=len(y) == 7,
                  existing={"near", "full"} <= y, position={"fixed", "scalar"} <= y,
                  distance={"local", "buffer", "exchange"} <= y)
    local = short["all"]["contrasts"]["local"]
    need(local["removed"] == 3 and isfinite(local["without_largest"]) and local["without_largest"] < 0)
    losses = track["all"]["levels"]
    return rf"""\paragraph{{A short neural window with a long continuation index.}}
We used F2 at step 11,778 (seed 42) to predict the last 256 tokens of each
of 40 packed development histories. All neural scores used CPU BF16.
Policy A combines a 4K neural window with a 524K index of earlier continuations.
Policy B uses the same 4K neural scores and mixes a local predictor with one
that carries credit to successive positions in a matched passage.
Both retain the learned pointer.
The recent index retains 266,240 positions including targets.
Exchange replaces only the first 258,048 positions of the index.

\begin{{table}}[!ht]
\caption{{Control loss minus policy loss in nats per target. Positive gains
favor the policy. Each of 10,000 bootstrap draws resamples ten reciprocal
pairs per language (English and Chinese). For each policy separately,
the simultaneous band radius is the 95th percentile of the largest
absolute centered error across its controls within a draw.
Counts give pairs with positive, negative and tied gains. The tie
tolerance is zero for A and \(10^{{-12}}\) for B.}}
\label{{tab:index-final}}
\centering
\footnotesize
\begin{{tabular}}{{@{{}}llrrrr@{{}}}}
\toprule
Policy & Control & Control loss & Gain & 95\% band & Pairs \\
\midrule
{rows_a}
\midrule
{rows_b}
\bottomrule
\end{{tabular}}
\end{{table}}

Policy A scored {losses['full']['mean']:.5f} and beat the native 524K reader
on all 20 pairs (Table~\ref{{tab:index-final}}). Against a 4K index it won
on only four pairs. Omitting the three largest gains left a mean of
\({local['without_largest']:.5f}\). Policy B scored {losses['keyed']['mean']:.5f}.
Comparing B with A changes the whole policy. Comparing B with unkeyed
carry isolates position tracking. All seven bands for B include zero. Neither policy established a benefit from the distant
opening. Both still index the full input.
"""


def verify():
    need(TEX.read_bytes() == render(load()).encode())


if __name__ == "__main__":
    print(render(load()), end="")
