"""Reconcile two public backoff studies, preserving their separate interval families."""

from math import fsum, isclose
import sys

from cycle_four_records import BASE, ROOT, need
import index_final_records as index

sys.path.insert(0, str(BASE))
try:
    from backoff_state import table as packed
    from backoff_shared import table as shared
finally:
    sys.path.pop(0)

TEX = ROOT / "results/backoff.tex"
PACKED = "backoff_state/result.json"
SHARED_TEXT = "backoff_shared/result.json"
SOURCES = {
    PACKED: "95233e82803a5dc6ed2d749cf9ebc70291dc45ae9ecacbc2ab54b2204db2b98b",
    SHARED_TEXT: "9428bba6bc7bb89b90e02a8a343a67aa88912eca668acde22216d8b1747fcbe3",
}
SHARED = {index.COPY, "shared_stages/evidence/all-11778.json"}
CONTROLS = {"base": "Exact keys", "fixed": "Fixed prior",
            "buffer": "Recent keys", "exchange": "Exchanged opening"}
READERS = ("F1", "F2", "H1", "H2", "Qwen")


def load():
    # Both public validators authenticate the design, implementation and parent.
    return {
        PACKED: packed.verify(BASE / PACKED, SOURCES[PACKED]),
        SHARED_TEXT: shared.verify(BASE / SHARED_TEXT, SOURCES[SHARED_TEXT]),
    }


def close(a, b):
    need(isclose(a, b, rel_tol=0, abs_tol=2e-12))


def line(panel, name, ref, adaptive, gain, radius, expected_positive):
    is_long = panel == "Packed"
    domains = ("english", "chinese") + (() if is_long else ("math", "qa"))
    for item in (ref, adaptive, gain):
        parts = item["by_domain"]
        need(set(parts) == set(domains))
        close(item["mean"], fsum(parts.values()) / len(domains))
    for d in domains:
        close(gain["by_domain"][d], ref["by_domain"][d] - adaptive["by_domain"][d])
    # Rebuild each band from levels and the single published radius for this family.
    delta = ref["mean"] - adaptive["mean"]
    close(delta, gain["mean"])
    lo, hi = delta - radius, delta + radius
    close(lo, gain["band95"][0])
    close(hi, gain["band95"][1])
    need(hi > 0 and (lo > 0) is expected_positive)
    signs = ("better", "worse", "tied") if is_long else ("positive", "negative", "ties")
    n = [gain[k] for k in signs]
    need(all(type(x) is int and x >= 0 for x in n) and sum(n) == (20 if is_long else 16))
    return " & ".join([
        panel, name, f"{ref['mean']:.5f}", f"{adaptive['mean']:.5f}",
        rf"\({delta:+.5f}\)", rf"\([{lo:+.5f},{hi:+.5f}]\)", "/".join(map(str, n)),
    ]) + r" \\"


def packed_rows(d):
    need(d["parent"] == index.SOURCES[index.COPY] and d["arm"] == "F2"
         and d["width"] == 524288 and d["opening"] == 258048 and d["positions"] == 10**10
         and d["pairs"] == 20 and d["targets"] == 40 * 256
         and d["bootstrap"] == dict(clusters=20, draws=10000, per_language=10, seed=42))
    result = d["results"]["all"]
    levels, gains = result["levels"], result["contrasts"]
    need(gains.keys() == CONTROLS.keys() and d["criteria"] == dict(joint=False, positive_lower=["base"]))
    need(gains["fixed"]["ci95"][0] > 0 and gains["fixed"]["band95"][0] < 0)
    work = d["activity"]["all"]
    base = work["effects"]["base"]
    close(base["positive"] + base["negative"], gains["base"]["mean"])
    need(base["wins"] < base["losses"] and gains["base"]["better"] == 20
         and base["wins"] + base["losses"] <= work["eligible"] <= d["targets"])
    return [line("Packed", label, levels[k], levels["backoff"], gains[k],
                 result["radius"], k == "base") for k, label in CONTROLS.items()]


def text_rows(d):
    need(d["parent"] == "1eaeb09b2c068bca45969dbf35ac027b2365cfa9815f042bdcce620632c18e6e"
         and d["documents"] == 16 and d["targets"] == 16 * 256 and d["width"] == 4096
         and d["bytes"] == 15312 and d["draws"] == 10000
         and d["method"] == "equal-domain-ratio-of-sums"
         and d["units"] == "bits per UTF-8 target byte" and d["reference"] == "Qwen3.5-4B")
    readers = d["readers"]
    need(set(readers) == set(READERS) and d["decision"] == dict(
        all_positive=False, positive=list(READERS[:-1]), negative=[], unresolved=["Qwen"]))
    ref = readers["Qwen"]["levels"]
    for policy in ("keyed", "adaptive"):
        need(all(ref[policy]["mean"] < readers[a]["levels"][policy]["mean"] for a in READERS[:-1]))
        gap = d["gaps"][policy]
        close(gap["mean"], readers["F2"]["levels"][policy]["mean"] - ref[policy]["mean"])
        need(0 < gap["ci95"][0] < gap["ci95"][1])
    change = d["gaps"]["keyed"]["mean"] - d["gaps"]["adaptive"]["mean"]
    close(change, d["narrowing"]["mean"])
    close(change, readers["F2"]["gain"]["mean"] - readers["Qwen"]["gain"]["mean"])
    need(change > 0)
    return [line("4K", a if a != "Qwen" else d["reference"], readers[a]["levels"]["keyed"],
                 readers[a]["levels"]["adaptive"], readers[a]["gain"], d["radius"],
                 a != "Qwen") for a in READERS]


def render(data):
    p, s = data[PACKED], data[SHARED_TEXT]
    need(p["seed"] == s["seed"] == 42 and p["step"] == s["step"] == 11778
         and p["split"] == s["split"] == "development")
    table = packed_rows(p) + [r"\midrule"] + text_rows(s)
    work = p["activity"]["all"]
    token = work["effects"]["base"]
    gap = s["gaps"]["adaptive"]
    lo, hi = gap["ci95"]
    return r"""\subsection{Shorter keys after an exact continuation miss}
\label{app:backoff}
Continuous caches compare hidden states by dot product
\citep{grave2017cache}. Infini-gram uses suffix arrays for
unbounded \(n\)-gram backoff over an external corpus
\citep{liu2024infinigram}. The Generalized Induction-Head Model
combines exact and neural similarity matches within the input
\citep{kim2025induction}. Here we measure the effect of shorter
exact keys on fixed predictions within each observed prefix.

Use the position tracker \(B\) (Table~\ref{tab:index-final}) on every
four-token match. On a miss, each shorter expert predicts
\((31B+R_j)/32\) for a suffix of length \(j=1,2,3\). The empirical
distribution \(R_j\) counts the four most recent observed successors, including
duplicates. Use all available successors up to four, and revert to
\(B\) if none exist.

\begin{table}[!ht]
\caption{Reference minus adaptive loss. Packed rows compare four controls
to intact adaptive F2 in nats per target. Each 4K row compares that
reader's exact baseline to adaptive backoff in bits per UTF-8 target byte.
Signs count positive, negative and tied gains by pair or text.}
\label{tab:backoff}
\centering
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}llrrrrr@{}}
\toprule
Panel & Control or reader & Reference & Adaptive & Gain & Joint 95\% band & Signs \\
\midrule
""" + "\n".join(table) + rf"""
\bottomrule
\end{{tabular}}
\end{{table}}

\paragraph{{Updating the mixture.}}
Start each scored suffix with weight \(1/2\) on \(B\) and \(1/6\)
on each shorter expert. After each accepted token, multiply each weight
by the probability that expert assigned to it and renormalize. The
normalizers telescope, so any prefix from reset has at least half the
likelihood assigned by \(B\). Cumulative excess loss is therefore at most
\(\log 2\) nats. The fixed control resets every token and loses this guarantee.

\paragraph{{Packed histories.}}
We retained all {p['targets']:,} targets across 40 packed 524K histories
using a 4K neural window. Short keys applied only at the
{work['eligible']:,} misses. Loss fell on {token['wins']:,} targets and rose
on {token['losses']:,}, yet fell on average in all 20 pairs.
Only the simultaneous band against \(B\) lay above zero
(Table~\ref{{tab:backoff}}). Against the fixed prior, only the
pointwise interval excluded zero. We held \(B\) fixed and varied
only the short-key index. Limiting it to the final 266,240 positions
or swapping the first 258,048 within each pair left the value of
distant matches unresolved.

\paragraph{{Shared text.}}
Here the entire index fits inside 4K. Each reader, including
Qwen, starts from its own neural probabilities and uses the same
lookup policy. Backoff improved all four students at 10B training positions.
Its effect on Qwen3.5-4B was unresolved. Qwen still had the lowest
loss. The adaptive F2 minus Qwen gap was \({gap['mean']:+.5f}\)
bits per byte (pointwise paired 95\% interval
\([{lo:+.5f},{hi:+.5f}]\)). This panel reuses just 16 texts,
four each in English, Chinese, math and QA. Each has 3,840
prefix tokens and 256 targets. We averaged within-domain ratios
of total bits to target bytes, recomputing denominators in each draw.

Neither panel met its criterion of strictly positive simultaneous
lower bounds throughout. Within each panel, 10,000 paired bootstrap draws
resampled ten pairs per language (English and Chinese) or four texts
per domain. The common radius is the 95th percentile of the
largest absolute centered error across that panel's gains.
These development intervals exclude variation across training seeds.
The comparisons cannot establish a learned attention gain or faster serving.
"""


def verify():
    need(TEX.read_text() == render(load()))


if __name__ == "__main__":
    print(render(load()), end="")
