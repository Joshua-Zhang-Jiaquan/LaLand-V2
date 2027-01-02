"""Check the calibrated reader and the distinct opening-only diagnostic."""

from math import isclose
import sys

from cycle_four_records import BASE, ROOT, need
import backoff_records as backoff
import ordinary_records as prior
import read_control_records as control

sys.path.insert(0, str(BASE))
try:
    from archive_calibration import table as archive
    from calibrated_cache import table as cache
    from distant_effect import check as effects
    import distant_opening as distant
    from lookup_effect import table as lookup
    from ordinary_backoff import read
    from shared_calibration import table as shared
finally:
    sys.path.pop(0)

TEX = ROOT / "results/calibration.tex"
CACHE, CHANGE, PACKED, TAILS, SHARED_TEXT = (
    f"{k}/result.json" for k in ("calibrated_cache", "lookup_effect", "archive_calibration",
                                 "distant_opening", "shared_calibration")
)
STATUS = "tail_scope/status.json"
QUALIFIED = "tail_scope/qualification.json"
SOURCES = {
    CACHE: "f2f49014a4770d95ebe93e77769615b147dc41bf91c1f8d18573968eb5add947",
    CHANGE: "dc26ffa85251bf7dc3d6815f623906605458964b70035e583c2691b013b25dd8",
    PACKED: "cb3ee225a275df0bdd34c63510c8503d510776598cdd823d7b0637acc35364ff",
    TAILS: "51596cde3d9aabcdca4949e932d551add5e92703e76be7152312a27402a967d6",
    SHARED_TEXT: "d147a3989b258771b39fa3af5e4903b2ccd6fdd23d106088fb0883e166180861",
    STATUS: "16b583ed555cddf8bcf45729be4ddca499eaa52cd5ff725a617a9cd184ab8ca4",
    QUALIFIED: "5c67220db277f4ac2c9ed4c9c582d3bcc00e6d1fb755fe812df4ed75a8d8c91a",
}
SHARED = backoff.SHARED | {prior.TEXT, prior.REPEAT, control.FIXED, control.BOUNDARY,
                            backoff.PACKED, backoff.SHARED_TEXT, backoff.index.SHORT}
MAIN = r"""On 240 development documents we held F2's neural input at
4K and calibrated the weight on successor counts as each suffix
unfolded. Cropping the lookup from 16K to 4K raised loss by
0.058 nats per target. Swapping the opening raised it by
0.063 (Table~\ref{tab:calibration}). The full index still
requires reading all 16K tokens. This gain isolates the role
of lookup history under a fixed model. Opening effects
beyond 262K remained uncertain."""


def load():
    return {k: read(BASE / k, pin) for k, pin in SOURCES.items()}


def close(x, y):
    need(isclose(x, y, rel_tol=0, abs_tol=2e-12))


def validate(d):
    c = cache.verify(d[CACHE])
    x = lookup.validate(d[CHANGE])
    p = archive.reconcile(d[PACKED], *archive.parents())
    s = shared.reconcile(d[SHARED_TEXT], shared.parent())
    need(c["parent"] == prior.SOURCES[prior.TEXT] and x["parent"] == SOURCES[CACHE]
         and p["parent"] == backoff.SOURCES[backoff.PACKED]
         and s["parent"] == backoff.SOURCES[backoff.SHARED_TEXT])
    # Recover the public source and reader commitments without touching the private archive.
    h = distant.controls(d[QUALIFIED], SOURCES[QUALIFIED])
    t = d[TAILS]
    effects.verify(t, distant.pins(h, t["metadata"]["capture"]))
    status = d[STATUS]
    need(distant.digest(status) == d[QUALIFIED]["audit"] and status["distance"] == 266241
         and status["domains"] == {"math": 19, "zh": 1} and status["pairs"] == t["pairs"] == 20
         and status["targets"] == t["targets"] == 40*256 and h["checkpoint"] == c["checkpoint"])
    need(c["step"] == h["step"] == p["step"] == s["step"] == 11778
         and c["positions"] == h["positions"] == p["positions"] == 10**10
         and c["arm"] == h["arm"] == p["arm"] == "F2" and h["crop"] == 3840
         and all(z["seed"] == 42 and z["draws"] == 10000 for z in (c,x,p,s)))
    need(c["decision"] == dict(calibration="gain", address="unresolved", extra_history=True)
         and c["documents"] == x["documents"] == 240 and c["pairs"] == x["pairs"] == 120
         and c["targets"] == x["targets"] == 240*256 and len(c["contrasts"]) == 4
         and c["views"]["intact"]["cost"]["supported"] == 27130
         and len(x["effects"]) == 12 and c["state"]["calibrated_addresses"] == 0)
    need(p["population"] == "constructed" and p["width"] == 524288 and p["pairs"] == 20
         and p["width"]-p["opening"] == 266240 and p["targets"] == 40*256
         and p["minimum_lag"] == p["width"]-256-p["opening"]-15 > 262144
         and not p["decision"]["extra_history"] and not t["simultaneous"]["passed"])
    need(s["documents"] == 16 and s["bytes"] == 15312 and s["width"] == 4096
         and s["decision"] == dict(positive=["F1","F2","H1","H2"], negative=[],
                                   unresolved=["Qwen"], all_positive=False))
    return c, x, p, t, s


def band(e, point, radius, positive):
    close(e["mean"], point)
    lo, hi = point-radius, point+radius
    close(e["band95"][0], lo)
    close(e["band95"][1], hi)
    need(lo < hi and hi > 0 and (lo > 0) is positive)
    return rf"\({point:+.6f}\)", rf"\([{lo:+.6f},{hi:+.6f}]\)"


def rows(c, x, p, t):
    lines = []

    def add(group, label, e, delta, radius, positive=False):
        gain, limits = band(e, delta, radius, positive)
        wins = e["better"] if "better" in e else e["positive"]
        total = 120 if group in ("Ordinary", "Follow-up") else 20
        need(0 <= wins <= total)
        lines.append(f"{group} & {label} & {gain} & {limits} & {wins}/{total}" + r" \\")

    lv = {k: v["mean"] for k, v in c["levels"].items()}
    for k, control, label in (("calibration","intact","Original adaptive"),
                              ("history","calibrated4","Crop to 4K"),
                              ("opening","calibrated_exchange","Swap opening")):
        e = c["contrasts"][k]
        add("Ordinary", label, e, lv[control]-lv["calibrated16"], c["critical"]*e["scale"], True)

    # Independently reconstruct interaction signs from the four cell means.
    for k, earlier, now in (("crop", "adaptive4", "calibrated4"),
                            ("swap", "exchange", "calibrated_exchange")):
        delta = (lv[now]-lv["calibrated16"]) - (lv[earlier]-lv["intact"])
        e = x["effects"][k+" C minus A"]
        need(e["unscaled95"][0] < 0 < e["unscaled95"][1])
        add("Follow-up", "Change in "+k+" effect", e, delta, x["critical"]*e["scale"], k=="swap")
    e = x["effects"]["intact F minus C"]
    add("Follow-up", "Fixed rates", e, lv["constant16"]-lv["calibrated16"],
        x["critical"]*e["scale"], True)
    for k,label in (("adaptive","Original adaptive"),("recent","Crop to recent"),
                    ("exchange","Swap opening")):
        e = p["contrasts"][k]
        need(e["excluded"] == 3 and e["trimmed"] < 0)
        add("Packed", label, e, p["levels"][k]["mean"]-p["levels"]["intact"]["mean"],
            p["critical"]*e["scale"])
    for k,label in (("recent","Recent only"),("swapped","Donor opening"),("full","Pooled index")):
        e = t["effects"][k+"_minus_remote"]
        add("Endings", label, e, t["means"][k]-t["means"]["remote"], t["simultaneous"]["radius"])
    need(len(lines) == 12)
    return "\n".join(lines)


def render(d):
    c, x, p, t, s = validate(d)
    table = rows(c, x, p, t)
    v = c["views"]["intact"]
    yes, no = (v["contributions"]["adaptive_"+k]["mean"] for k in ("supported","unsupported"))
    close(yes+no, c["contrasts"]["calibration"]["mean"])
    need(yes > 0 > no)
    shared_gains = {}
    for name, reader in s["readers"].items():
        levels = reader["levels"]
        delta = levels["adaptive"]["mean"]-levels["calibrated"]["mean"]
        shared_gains[name] = " ".join(band(reader["gain"], delta, s["radius"], name!="Qwen"))
    gap = s["gap"]
    close(gap["mean"], s["readers"]["F2"]["levels"]["calibrated"]["mean"]
          - s["readers"]["Qwen"]["levels"]["calibrated"]["mean"])
    need(0 < gap["ci95"][0] < gap["mean"] < gap["ci95"][1])
    return r"""\subsection{Which histories help a calibrated copy rule?}
\label{app:calibration}
We mixed the frozen 4K reader's probabilities with successor frequencies.
Each key supplied up to four recent votes. On four-token hits we
kept all longest ties up to 16 tokens. Otherwise we pooled
nonempty lists for keys of length one through three in that order.
After the first histogram, each list with \(n\) votes and \(d\) distinct
tokens receives weight \(n/(n+d)\) against the running distribution.
Each branch starts each suffix with uniform weights over copy fractions
\(0,1/32,1/2,15/16\). After observing a token we multiply the active
branch's weights by their likelihoods and normalize. We keep no position weights.
Without votes we use the neural forecast alone. The index still stores positions.

\begin{table}[!ht]
\caption{F2 at 10B positions. Gains are control minus intact loss
in nats per target, except for the two changes in effect defined below.
Wins count positive pairs. Each group has separate simultaneous limits.}
\label{tab:calibration}
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}llrrr@{}}
\toprule
Group & Control or contrast & Gain & Joint 95\% band & Wins \\
\midrule
""" + table + rf"""
\bottomrule
\end{{tabular}}
\end{{table}}

\paragraph{{Ordinary text.}}
On the 240 documents in Table~\ref{{tab:ordinary-backoff}}, the intact
16K lookup scored \({c['levels']['calibrated16']['mean']:.6f}\).
Both history controls raised loss (Table~\ref{{tab:calibration}}).
Against original adaptive backoff, the {v['cost']['supported']:,} targets
with a direct vote contributed \({yes:+.6f}\) and the rest
\({no:+.6f}\), each divided by all {c['targets']:,} targets.

The descriptive follow-up reused known means. We subtracted
the original crop or swap effect from its calibrated counterpart.
The standardized band excluded zero for the swap difference alone. Both unscaled bands span zero.
Fixed rates use identical pooling with fractions \(1/2\) and \(1/32\), so the difference includes both prior
choice and adaptation.

\paragraph{{Beyond 262K.}}
On 40 constructed 524K histories we rebuilt both lookup branches after
removing or swapping the first {p['opening']:,} tokens. An opening-dependent
successor is at least {p['minimum_lag']:,} positions back.
All three means reversed sign upon dropping each contrast's three
largest positive pairs. Separately, we scored endings of 40 training
records whose earlier segments the model had seen. Here a distinct
predictor adaptively mixed recent backoff with votes from a separate
opening index at least {d[STATUS]['distance']:,} positions back.
The pooled control uses one index. Of 20 pairs, 19 were math
and one Chinese. All six bands span zero.

\paragraph{{Shared text.}}
On the separate 16 familiar 4K texts, calibration improved all four
students over adaptive backoff. Gains in bits per UTF-8 target byte
were {shared_gains['F2']} for F2 and {shared_gains['Qwen']} for Qwen3.5-4B.
Calibrated Qwen retained a lead of \({gap['mean']:.6f}\) over calibrated F2
(pointwise 95\% interval \([{gap['ci95'][0]:.6f},{gap['ci95'][1]:.6f}]\)).

Bands use 95th percentiles from 10,000 paired bootstrap draws. The first three groups
resample pairs within domain or language and use the maximum absolute
centered error scaled by each effect's bootstrap SD across 4, 12 and 3
contrasts respectively. Endings resample pairs without strata. Shared
text resamples documents within domain and recomputes each domain's
bits-to-bytes ratio before averaging. These last two families use unscaled
maxima across three and five contrasts. These one-seed diagnostics
cannot establish generalization or attribute gains to the learned loop.
"""


def verify(main):
    need(TEX.read_text() == render(load()) and main.count(MAIN) == 1)


if __name__ == "__main__":
    print(render(load()), end="")
