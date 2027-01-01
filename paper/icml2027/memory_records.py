"""Rebuild the final reader diagnostics from public aggregates and CPU clocks.

The source checks authenticate the recorded bootstrap limits. No example-level
resampling, model evaluation or timing runs enter the paper replay.
"""
from hashlib import sha256
from math import isclose
import sys

from cycle_four_records import BASE, ROOT, need
import index_final_records as index
import opening_records as opening
import read_control_records as prior

sys.path.insert(0, str(BASE))
try:
    from endpoint_correction import fetch
    from first_read import report as read
    import first_latency as latency
    from remote_association import table as association
    from horizon_evidence import table as horizon
finally:
    sys.path.pop(0)

TEX = ROOT / "results/memory.tex"
READ = "first_read/evidence/F1.json"
TIME = "first_latency/result.json"
ASSOC = "remote_association/result.json"
MIX = "horizon_evidence/result.json"
SOURCES = {
    READ: "7e3fb91ec26cf6b39e3aaeac33ddee833eebb058dc3929f1d0667b0513218dc0",
    TIME: "58862ab4a0209f363cf2e7959ff7dc7c9f6c93929c3ef40fbcb4a62312ea1f4f",
    ASSOC: "bd0b5c04bfabc43dddc3a1a991e9fc615f3912358f843665aa75e7b4d9ef2658",
    MIX: "32debaa241255d0f1c9be1c6bcc8f66f51a0ccde69c956910c5be41240521121",
}
SHARED = {opening.SOURCE, index.SHORT, prior.FIXED, prior.BOUNDARY,
          "boundary_snapshot/evidence/F1-11778.json"}
CONTROLS = {
    "truncated": "Mixture, opening removed",
    "exchanged": "Mixture, opening exchanged",
    "local": "4,096-token child",
    "buffer": "266,240-token child",
    "full": "524,288-token child",
    "equal": "Uniform blend at each token",
    "global": "Global posterior alone",
}


def load():
    return {k: fetch(BASE / k, pin) for k, pin in SOURCES.items()}


def validate(data):
    r, t, a, h = (data[k] for k in (READ, TIME, ASSOC, MIX))
    estimates = read.verify(r, "F1", prior.SOURCES[prior.FIXED])
    latency.verify(t)
    association.verify(a["results"])
    horizon.verify(h)
    f2, clock, b = r["other_header"], t["identity"], a["binding"]
    need(clock["boundary"] == f2["boundary"] == b["boundaries"][-1] and
         clock["checkpoint"] == f2["checkpoint"] == b["checkpoint"] and
         clock["prefix"] == 16128 and clock["accepted"] == 8 and
         clock["threads"] == clock["batch"] == 1 and len(t["pairs"]) == 8)
    need(estimates["primary"]["passes"] is True and
         a["results"]["both_positive"] is False and h["selection"] is False and
         h["decisions"] == dict(distance=False, adaptation=False, joint=False))

    # Check that both opening analyses reuse the same ordered histories.
    src = fetch(BASE / opening.SOURCE, opening.PIN)
    old = fetch(BASE / index.SHORT, index.SOURCES[index.SHORT])
    plan = sha256((association.HERE / "DESIGN.md").read_bytes()).hexdigest()
    need(b["design"] == association.DESIGN == plan
         and b["ordered"] == src["ordered"] and b["histories"] == old["docs"]
         and b["native_summary"] == old["evidence"] == opening.PIN
         and b["native_archive"] == old["receipt"] == src["receipt"]
         and h["parent"] == index.SOURCES[index.SHORT]
         and a["direct"] == a["mutated"] == 8 and a["intact_and_exchange"] == 80)
    for k in ("checkpoint", "arm", "population", "reader", "positions", "precision",
              "seed", "split", "step", "torch", "numpy"):
        need(b[k] == old[k] == src["binding"][k])
    need(b["select"] is False and old["select"] is False
         and b["split"] == "development" and b["population"] == "constructed")
    native = src["results"]["effects"]["all"]
    need(a["results"]["effects"]["native_exchange"] == native["off_forced_identity"]
         and a["results"]["levels"]["short"] == native["off_short"])
    need(old["geometry"] == dict(width=524288, local=4096, buffer=266240, targets=256,
                                  minimum_distance=265985, exchange=258048))
    paths = old["results"]["outcomes"]["all"]["paths"]
    for k, ref in (("local", "short.local"), ("buffer", "short.buffer"),
                   ("full", "short.full"), ("neural_short", "short.native"),
                   ("neural_long", "long.native")):
        need(isclose(h["loss"][k], paths[ref]["mean"], rel_tol=0, abs_tol=1e-12))
    need(set(CONTROLS) == {k for k, row in h["contrasts"].items() if "joint" in row["bands"]})
    for row in h["contrasts"].values():
        need(all(lo < 0 < hi for lo, hi in row["bands"].values()))
    need(h["contrasts"]["exchanged"]["removed"] == 3 and
         h["contrasts"]["exchanged"]["trimmed"] < 0 and
         h["loss"]["global"] < h["loss"]["final"] < h["loss"]["conditional"])


def controls(h):
    lines = []
    for k, label in CONTROLS.items():
        c = h["contrasts"][k]
        lo, hi = c["bands"]["joint"]
        lines.append(rf"{label} & {h['loss'][k]:.6f} & \({c['mean']:+.6f}\) & "
                     rf"\([{lo:+.5f}, {hi:+.5f}]\) & "
                     rf"{c['positive']}/{c['negative']}/{c['tied']} \\")
    return "\n".join(lines)


def effect(e):
    lo, hi = e["simultaneous95"]
    return rf"\({e['mean']:+.6f}\,[{lo:+.6f},{hi:+.6f}]\)"


def render(data):
    validate(data)
    e = data[READ]["estimates"]
    losses = e["heads"]["native"]["long"]["levels"]
    saved, cost = (e["primary"][k + "_percent"] for k in ("retained", "degradation"))
    cpu = data[TIME]["summary"]["all"]["cpu"]
    total = cpu["total"]["ratio"]
    effects = data[ASSOC]["results"]["effects"]
    h = data[MIX]
    return rf"""\subsection{{Which reads matter at the final checkpoint?}}
\label{{app:memory}}
We reuse development panels at 10B training positions (seed 42).
All comparisons are exploratory. Loss is in nats per target.

\paragraph{{One read per block.}}
On 256 ordinary 16K documents, CPU BF16 loss was {losses['one']['mean']:.6f}
for F1 and {losses['off']['mean']:.6f} for F2 using its first state and original
pointer bias (Appendix~\ref{{app:read-controls}}). Both kept direct copying.
The reduction relative to F1 was {saved['mean']:.4f}\% (lower bound
{saved['lower95']:.4f}\%). Relative to two-read F2 ({losses['live']['mean']:.6f}),
dropping the second read changed loss by \({cost['mean']:+.4f}\%\) (upper bound
\({cost['upper95']:+.4f}\%\), below the exploratory \(0.10\%\) tolerance).
These one-sided Bonferroni bounds target joint 95\% coverage with
10,000 paired document draws stratified by domain. Matching reads at
inference cannot isolate how training changed the weights.

\paragraph{{Time on one CPU thread.}}
Eight order-balanced F2 pairs used two generated 16,128-token prefixes.
The median paired ratio of two-read to one-read CPU time was
{cpu['proposal']['ratio']['median']:.3f} for block preparation alone and
{total['median']:.3f} (range {total['minimum']:.3f}--{total['maximum']:.3f})
including prefill and eight forced predictions. Each prediction recomputed
the 32-slot decoder. This excludes loading and block writeback and
establishes no end-to-end speedup.

\paragraph{{Linear memory at 524K.}}
On the 40 packed histories of Appendix~\ref{{app:opening}}, we fixed recent
page addresses and disabled direct copying. In each head we replaced the
opening's key--value sum with the outer product of key feature totals and
mean value. On intact inputs, native minus factorized loss was
{effect(effects['intact_gain'])}. The change in exchange penalty
(factorized minus native, each exchanged minus intact) was
{effect(effects['interaction'])}. Both simultaneous 95\% bands span zero.
Remote keys can still change the share of mass assigned to the opening.

\paragraph{{One lookup at three horizons.}}
On the same histories we kept 4K F2 predictions \(P\) fixed, pointer active.
One prefix lookup supplies three index lengths (Table~\ref{{tab:memory}}).
At each length a child forms a Bayesian mixture of \(P\) and a rule averaging
\(P\) and successor frequencies among the longest of up to four matches
(4--16 tokens). A miss gives \(P\). The global posterior \(G\) mixes these children. The conditional
posterior \(K\) keeps separate weights by longest full match (none, 4--7,
8--15, 16). Starting from uniform priors, we update all three shared
children, global weights, active bin and outer mixture after each target.
The posterior over \(G,K\) scored
{h['loss']['final']:.6f}, above \(G\) ({h['loss']['global']:.6f})
and below \(K\) ({h['loss']['conditional']:.6f}).
Both distance and adaptation tests failed.
Omitting the three pairs with the largest gains over exchange left a mean of
\({h['contrasts']['exchanged']['trimmed']:+.5f}\).

\begin{{table}}[!ht]
\caption{{Reference loss minus mixture loss. The first two controls alter
only the index opening (258,048 positions). The last five test adaptation.
All within-test and joint 95\% bands span zero. We show joint bands and
positive/negative/tied pairs. Here and for linear memory the radius
is the 95th percentile of maximum absolute centered error in 10,000 bootstrap
draws of ten reciprocal pairs per language.}}
\label{{tab:memory}}
\centering
\footnotesize
\begin{{tabular}}{{@{{}}lrrrr@{{}}}}
\toprule
Reference & Loss & Gain & Joint band & Pairs \\
\midrule
{controls(h)}
\bottomrule
\end{{tabular}}
\end{{table}}

\paragraph{{Cumulative loss from reset.}}
Write \(C_{{jb}}\) for the product of child \(j\)'s assigned probabilities
in bin \(b\) on any prefix of the 256 scored tokens. Using sequence
probabilities, Bayesian updating gives \(C_j=\prod_b C_{{jb}}\ge P/2\)
and \(G=\sum_j C_j/3\). By arithmetic--geometric means,
\(K=\prod_b(\sum_j C_{{jb}}/3)\ge(\prod_j C_j)^{{1/3}}\ge P/2\).
Children agree on misses. Each of the three other bins retains at least a third
of any child's likelihood, so \(K\ge C_j/27\).
Thus \((G+K)/2\ge\max(P/2,5\max_j C_j/27)\).
Excess loss is at most \(\log 2\) against \(P\) and \(\log(27/5)\)
against the best fixed child, in cumulative nats. On intact histories the
largest observed excess over \(P\) was {h['regret']['intact']['neural']['largest']:.6f}.
These bounds start at reset and need not hold on interior intervals.
"""


def verify():
    need(TEX.read_bytes() == render(load()).encode())


if __name__ == "__main__":
    print(render(load()), end="")
