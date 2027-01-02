"""Reconcile ordinary development loss, repeat coverage and separate request clocks."""

from math import fsum, isclose
from statistics import median
import sys

from cycle_four_records import BASE, ROOT, need
import backoff_records as earlier
import distant_records as distant
import read_control_records as prior

sys.path.insert(0, str(BASE))
try:
    import adaptive_latency as latency
    from direction_cases import table as direction
    from ordinary_backoff import read, table as ordinary
    from repeat_contribution import table as repeat
finally:
    sys.path.pop(0)

TEX = ROOT / "results/ordinary.tex"
TEXT = "ordinary_backoff/result.json"
REPEAT = "repeat_contribution/result.json"
CPU = "adaptive_latency/result.json"
DIRECTION = "direction_cases/result.json"
SOURCES = {
    TEXT: "e9157f750b73beb7f5d9ef2ec55fd094433dba87ebd23ea12918431d61057db3",
    REPEAT: "ac924d1ba670b690631fb1a369d8611eafd5c552d65f203599e98c57c4eabe12",
    CPU: "f744071ad5401d2e649755c73ea99f0878953b743eee28f51e5338c3482977cc",
    DIRECTION: "c32e24ec52a0c6152c19f4f49e21d670dd530c56493283dd3a376d1de0b16ecb",
}
PREEXPOSURE = distant.STUDY[distant.PRIMARY]
SHARED = {earlier.SHARED_TEXT, prior.FIXED, prior.BOUNDARY, PREEXPOSURE}
CONTRASTS = {
    "short_keys": ("keyed4", "adaptive4"),
    "more_history": ("adaptive4", "intact"),
    "opening": ("exchange", "intact"),
    "neural": ("native16", "intact"),
}
NAMES = dict(keyed4="K4", adaptive4="A4", intact="A16", exchange="X16", native16="N16")
# Recorded percentiles from 10,000 PCG64 draws. The result pin binds these to the clocks.
LIMITS = [1.1817151169658322, 1.429470905656426]


def load():
    return {name: read(BASE / name, pin) for name, pin in SOURCES.items()}


def close(x, y):
    need(isclose(x, y, rel_tol=0, abs_tol=2e-12))


def rows(d):
    ordinary.validate(d)
    need(d["parent"] == prior.SOURCES[prior.FIXED]
         and d["earlier"] == earlier.SOURCES[earlier.SHARED_TEXT]
         and d["documents"] == d["source_count"] - d["excluded"] == 4 * 60
         and d["targets"] == d["documents"] * 256 and d["pairs"] == 4 * 30
         and d["decision"] == dict(short_keys=True, extra_history=False,
                                   below_native16=True, all_pass=False))
    lines = []
    for name, (left, right) in CONTRASTS.items():
        e = d["estimates"][name]
        l, r = (d["levels"][key]["mean"] for key in (left, right))
        gain = l - r
        lo, hi = gain - d["radius"], gain + d["radius"]
        close(gain, e["mean"])
        close(lo, e["band95"][0])
        close(hi, e["band95"][1])
        need(e["ci95"][0] > 0 and (lo > 0) == (name in ("short_keys", "neural"))
             and e["ties"] == 0 and lo < gain < hi)
        lines.append(" & ".join([
            NAMES[left], NAMES[right], f"{l:.5f}", f"{r:.5f}", rf"\({gain:+.5f}\)",
            rf"\([{lo:+.5f},{hi:+.5f}]\)", f"{e['positive']}/{e['negative']}",
        ]) + r" \\")
    return "\n".join(lines)


def contributions(d, record):
    need(record["parent"] == SOURCES[TEXT] and record["terms"] == d["terms"])
    effects = repeat.verify(record)["pooled"]["effects"]
    levels = d["levels"]
    short = effects["short_keys"]["total"]
    close(short["current"], levels["keyed4"]["mean"] - levels["fixed4"]["mean"])
    close(short["carried"], levels["fixed4"]["mean"] - levels["adaptive4"]["mean"])
    need(short["current"] > short["carried"] > 0)
    # Only native 4K has per-token scores for this split. Native 16K has suffix means.
    sparse = effects["sparse16"]
    yes = [sparse["length"][k] for k in ("one", "two", "three", "four_plus")]
    count, direct = sum(v["n"] for v in yes), fsum(v["gain"] for v in yes)
    no = sparse["length"]["unsupported"]
    need(count + no["n"] == d["targets"] and direct > 0 > no["gain"])
    total = levels["native4"]["mean"] - levels["intact"]["mean"]
    close(direct + no["gain"], total)
    return short, count, direct, no, total


def clocks(t, checkpoint):
    # identity() only checks code, public receipts and generated prompt digests.
    h = t["identity"]
    need(h == latency.identity() and h["checkpoint"] == checkpoint and h["clock_unit"] == "ns"
         and h["batch"] == h["threads"] == 1 and h["accepted"] == 8 and h["requests"] == 48)
    blocks = t["blocks"]
    need(len(blocks) == 12)
    times = {name: [] for name in ("cpu", "wall")}
    for b, (i, name, order) in zip(blocks, latency.blocks(), strict=True):
        ctrl = t["controls"][name]
        need(b["case"] == name and b["pass"] == i and ctrl["A16"]["initial"] == name
             and ctrl["A4"]["initial"] == "absent")
        for key in ("A4", "A16"):
            need(ctrl[key]["full"] == ctrl[key]["unpacked"]
                 and ctrl[key]["native"] == ctrl["N4"]["native"])
        for clock, series in times.items():
            obs = {}
            for row, path in zip(b["runs"], order, strict=True):
                need(row["path"] == path and row["signature"] == ctrl[path]["full"])
                ns = row[clock]
                need(len(ns) == 3 and all(type(x) is int and x > 0 for x in ns))
                obs[path] = (*ns, ns[0] + ns[1], sum(ns))
            series.append(obs)
    for clock, series in times.items():
        report = t["report"][clock]
        for j, col in enumerate(("prefill", "first", "later", "ttft", "total")):
            for path in latency.PATHS:
                need(report["timings"][path][col] == median(b[path][j] for b in series))
            for a, b in latency.PAIRS:
                ratios = [r[a][j] / r[b][j] for r in series]
                expected = dict(low=min(ratios), high=max(ratios), median=median(ratios),
                                faster=sum(x > 1 for x in ratios))
                if (clock, a, b, col) == ("cpu", "N16", "A16", "total"):
                    need(1 < min(ratios) <= LIMITS[0] < median(ratios) < LIMITS[1] <= max(ratios))
                    expected.update(ci95=LIMITS, met=True)
                need(report["ratios"][a + "/" + b][col] == expected)
    return t["report"]["cpu"]["ratios"]["N16/A16"]["total"]


def source_signs(d):
    records = direction.validate(d)["cases"]
    need(d["panel"] == distant.SOURCES[PREEXPOSURE] and d["step"] == 11650
         and d["split"] == "training" and d["minimum_distance"] == 262145)
    # Positive favors intact. Check both comparisons on each of the two sources.
    for item, sign in zip(records, (-1, 1), strict=True):
        intact, donor = (condition[0][0] for condition in item["levels"])
        need(sign * intact > 0 and sign * (intact - donor) > 0)


def render(data):
    d = data[TEXT]
    table = rows(d)
    short, count, direct, no, total = contributions(d, data[REPEAT])
    cpu = clocks(data[CPU], d["checkpoint"])
    lo, hi = cpu["ci95"]
    source_signs(data[DIRECTION])
    return r"""\paragraph{Does the gain transfer to other documents?}
Excluding the 16 shared sources left 240 familiar development
documents, 60 per domain. We scored 256 tokens each with frozen
F2 at 10B positions (seed 42).
Native N4 and N16 start with 3,840 and 16,128 tokens respectively.
Both retain the trained pointer. All sparse policies reuse N4's
teacher-forced probabilities. A4 and A16 apply adaptive backoff with
indices over the short and full prefixes respectively. K4 uses only
the exact tracker within 4K. X16 swaps the first 12,288 index tokens
within domain pairs, which can disrupt coherence.

\begin{table}[!ht]
\caption{Ordinary text loss in nats per target. Gain is left minus
right. Counts give positive and negative pairs. The simultaneous
bands use the same maximum error rule across these four gains
with 10,000 bootstrap draws of 30 reciprocal pairs per domain.}
\label{tab:ordinary-backoff}
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}llrrrrr@{}}
\toprule
Left & Right & Left loss & Right loss & Gain & Joint 95\% band & Pairs \\
\midrule
""" + table + rf"""
\bottomrule
\end{{tabular}}
\end{{table}}

Short keys helped even within 4K. A16 also beat N16
(Table~\ref{{tab:ordinary-backoff}}). That comparison changes both
neural context and readout. The two tests of additional index history
had positive pointwise lower bounds. Both simultaneous bands include
zero, so the joint criterion failed. All policies retain both trained
reads, leaving the loop's contribution unresolved.

\paragraph{{Which predictions improved?}}
Of the K4 to A4 gain, \({short['current']:.5f}\) nats came from adding
short keys at fixed prior weights and \({short['carried']:.5f}\) more
from adapting the copy weights. This split is descriptive.
At fixed neural scores, N4 (\({d['levels']['native4']['mean']:.5f}\))
minus A16 averaged \({total:+.5f}\) nats per target.
The {count:,} targets receiving a direct vote for the observed token
contributed \({direct:+.5f}\), and the remaining {no['n']:,} contributed
\({no['gain']:+.5f}\), each divided by all {d['targets']:,} targets.
This post hoc split uses the answer and cannot guide prediction.

Separately, we fixed exact pages and disabled the pointer and external
lookups at step 11,650, before the updates assigned to the two training
sources in Table~\ref{{tab:distant}}. Keeping the first chunk's linear
state raised loss on A and lowered it on B against both a reset and
a donor opening.

\paragraph{{Generated request time.}}
We timed F2 at 10B on one CPU thread with BF16 and batch one.
Three generated prompts shared a suffix. The initial A16 lookup
found a full match, a short match or neither. We timed prefill,
index construction where used, greedy decisions and acceptance
of eight supplied tokens. A16 took less CPU time than N16
in all {cpu['faster']} paired blocks.
The median N16/A16 CPU ratio was \({cpu['median']:.3f}\times\)
(95\% interval \([{lo:.3f},{hi:.3f}]\), 10,000 paired bootstrap draws
within prompt). Four repetitions per prompt measure timing variation.
The result does not establish speed on natural text, long generations or GPUs.
"""


def verify():
    need(TEX.read_text() == render(load()))


if __name__ == "__main__":
    print(render(load()), end="")
