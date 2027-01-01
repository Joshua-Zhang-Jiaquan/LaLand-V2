"""Check both the displayed paired bands and the four underlying reader identities."""

import sys
from pathlib import Path

import four_way
from cycle_four_records import ARMS, BASE, need

sys.path.insert(0, str(BASE))
try:
    from reader_interaction import table as estimates
finally:
    sys.path.pop(0)

ARTIFACT = Path(__file__).resolve().parent / "results/query.tex"
PINS = {
    10882: "6405e0aa4acf39133d6e1487da74bdbb25368a98d1a6fbc77085399f3e18966f",
    11394: "cc391043fb6e394196e03f31b3dfe503c94c2a76531e3c674eb5a4b59fae5096",
    11650: "40883437d5f12b5341be1936f3ea86a916515206cc015a9f23d2a68deb6470cf",
    11778: "8f1e7baf0ef16e882ca8a0906170fb7125aa43283714164429d54d54547a0dea",
}
SOURCES = {f"reader_interaction/evidence/step-{n}.json" for n in PINS}
SHARED = {f"within_width/evidence/step-{n}.json" for n in PINS}
SHARED.update(f"window_gain/evidence/windows-{n}.json" for n in PINS)
SHARED.update(f"boundary_snapshot/evidence/{a}-{n}.json" for a in ARMS for n in PINS)


def observations():
    need(estimates.FINGERPRINTS == PINS)
    need(list(PINS) == [k for k in estimates.STAGES if k <= four_way.THROUGH])
    return estimates.verified()


def band(x):
    lo, hi = x["simultaneous95"]
    need(lo <= x["mean"] <= hi)
    return rf"\({x['mean']:+.4f}\,[{lo:+.4f}, {hi:+.4f}]\)"


def render(data):
    need(list(data) == list(PINS))
    rows = []
    for stage, measurements in data.items():
        cap = estimates.STAGES[stage][1]
        natural = measurements["ordinary"]["outcomes"]
        packed = measurements["constructed"]["outcomes"]
        full = natural["full"]
        # The subtraction holds on each draw. Scale estimates within each family.
        for outcome in (natural, packed):
            for name in ("flat", "hierarchy", "interaction"):
                val = outcome["short"][name]["mean"] + outcome["gain"][name]["mean"]
                need(abs(outcome["full"][name]["mean"] - val) < 1e-12)
            for field in ("short", "full", "gain"):
                s = outcome[field]
                need(abs(s["hierarchy"]["mean"] - s["flat"]["mean"]
                         - s["interaction"]["mean"]) < 1e-12)
        rows.append(
            f"{cap:,} & " + " & ".join([
                f"{full['flat']['mean']:+.4f}", f"{full['hierarchy']['mean']:+.4f}",
                band(full["interaction"]), band(natural["gain"]["interaction"]),
                band(packed["gain"]["interaction"]),
            ]) + r" \\"
        )
    return r"""\subsection{When does a second query help?}
\label{app:query}
We compare two training recipes within each architecture.
Define the second-query effect as one-query loss minus
two-query loss. Positive values favor the second query.
Subtract the flat effect from the H/L effect to measure
their interaction. To isolate sensitivity to added context,
subtract the corresponding 4K interaction. At each training
stage we score the last 256 targets in both crops. The
ordinary panel always ends at 16K. Packed examples end at
the current training width.

\begin{table*}[t]
\caption{Second-query effects in nats saved per target. The first three estimates
use ordinary 16K text. The final two columns give changes in the interaction
from extending a 4K prefix. Intervals are simultaneous within each panel and stage.}
\label{tab:query}
\centering
\small
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}rrrrrr@{}}
\toprule
Train width & Flat & H/L & Interaction & Change, ordinary & Change, packed \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}

Resample the same documents together across all four readers
and both crops, 10,000 times within each stratum. The ordinary
panel has 64 texts per domain. The packed panel has 20 histories
per language. For each panel and stage, form 15 contrasts.
These combine the two simple query effects, the average query
and architecture effects and their interaction with three outcomes
(short loss, longer loss and loss saved by extra history). Scale
absolute deviations from the observed estimates by their respective
bootstrap standard deviations. Use the 95th percentile of their
joint maximum to multiply each standard deviation. The resulting
symmetric bands are approximate. They omit seed uncertainty and
comparisons across panels or training stages. Target suffixes recur.

Training with a second query can affect the whole network.
The contrasts in Table~\ref{tab:query} therefore cannot isolate
the immediate consequence of applying that query at inference.
"""


def verify():
    expected = render(observations())
    need(ARTIFACT.read_text() == expected)


if __name__ == "__main__":
    print(render(observations()), end="")
