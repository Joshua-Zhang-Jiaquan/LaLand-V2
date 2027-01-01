"""Link the F2 prefix intervention to both published length panels and the same gates."""

from hashlib import sha256
from math import isclose
from pathlib import Path
import sys

import four_way
from cycle_four_records import BASE, need

sys.path.insert(0, str(BASE))
try:
    from remote_endpoint import table
    from opening_influence.analysis import verify as consistent
finally:
    sys.path.pop(0)

ARTICLE = Path(__file__).resolve().parent / "results/opening.tex"
SOURCE = "remote_endpoint/evidence/step-11778.json"
PIN = "fafb4781809b22d609156bfe9491625212d00adaf46b5e02966bb81e24290335"
COLS = (
    ("live_length", "Crop minus intact"),
    ("live_identity", "Exchange minus intact"),
    ("off_length", "Crop minus intact, no pointer"),
    ("off_identity", "Exchange minus intact, no pointer"),
    ("live_forced_identity", "Exchange, fixed addresses"),
    ("off_forced_identity", "Exchange, fixed addresses, no pointer"),
    ("zero", "Also disable linear memory"),
    ("live_feedback_full", "One minus two queries at 524K"),
    ("live_feedback_identity", "Change in exchange contrast with query two"),
)


INFLUENCE = "opening_influence/summary.json"
CACHE = "remote_length/trained-11778.json"
SOURCES = {SOURCE, INFLUENCE, CACHE}
INFLUENCE_PIN = "920e36260d9c51f3fe24cf96e6ff29dc76b78ee960f4670dc07bee2356f5a7d3"
CACHE_PIN = "480779cba07bfcf9568206855077a24ead999e1c0180ebe42eefb02f90092cd5"


def auxiliary(data):
    """Bind both post hoc leverage and predeclared sparse effects to these scores."""

    strength = table.read(BASE / INFLUENCE, INFLUENCE_PIN)
    cache = table.read(BASE / CACHE, CACHE_PIN)
    consistent(strength, data)
    need(strength["source"] == cache["evidence"] == PIN)
    need(strength["receipt"] == cache["receipt"] == data["receipt"])
    need(cache["geometry"] == data["binding"]["schedule"] and cache["step"] == 11778
         and cache["population"] == "constructed" and cache["split"] == "development")
    m = cache["metrics"]
    need((m["parents"], m["pairs"], m["targets"]) == (40, 20, 10240))
    z = m["scores"]["neural262"]["all"]
    for name in ("over_base", "over_buffer", "swap", "over_full", "over_static"):
        cell = z[name]
        need(isclose(cell["mean"], sum(cell["by_domain"].values()) / 2, abs_tol=2e-12))
    useful = all(z[k]["ci95"][0] > 0 for k in ("over_buffer", "swap"))
    adaptive = useful and all(z[k]["ci95"][0] > 0 for k in ("over_full", "over_static"))
    need(m["criteria"] == dict(useful=useful, adaptive=adaptive))
    need(not useful and z["over_buffer"]["ci95"][0] > 0)
    need(strength["both_negative_on_deletion"] == 1)
    return strength, z


def interval(q):
    a, b = q["ci95"]
    return rf"\({q['mean']:+.5f}\,[{a:+.5f},{b:+.5f}]\)"


def agreement(archive, source):
    step, _, observations = source
    need(step == 11778)
    h = archive["binding"]
    stages = h["approval"]["stages"]
    identity = set()
    for k, width in ((11650, 262144), (11778, 524288)):
        window = observations[f"window_gain/evidence/windows-{k}.json"]
        stats = window["results"]["constructed"]
        model = window["readers"]["F2"]
        need(window["ticket"] == h["approval"]["profile"] and model["reported_gate"] is True
             and stats["cases"] == stages[str(k)]["cases"]
             and model["evidence"] == stages[str(k)]["evidence"]
             and (stats["documents"], stats["suffix"], stats["cap"]) == (40, 256, width))
        identity.add(stats["targets"])
        if k == 11778:
            need(model["checkpoint"] == h["checkpoint"])
            logged = stats["metrics"]["nll"]["F2_full"]["mean"]
            need(isclose(logged, archive["anchor_comparison"]["reported_gpu_nll"],
                         abs_tol=1e-12, rel_tol=1e-12))
            need(h["approval"]["chains"][-1] ==
                 observations["gate_margins/evidence/F2-11778.json"]["chain"])
    need(len(identity) == 1)
    table.verify(archive["results"], archive["anchor_comparison"])


def observations():
    raw = table.load(PIN)
    agreement(raw, four_way.records())
    return raw


def render(data):
    r = data["results"]
    effect, drift = r["effects"], data["anchor_comparison"]
    z = r["zero_control"]
    table.verify(r, drift)
    verdict = ("Both lower limits exceeded zero." if r["native_both_positive"]
               else "The joint criterion failed.")
    control = (
        "Disabling both linear paths then eliminated every measured difference "
        "in decoder inputs and target losses."
        if z["exact"] else
        "The disabled control changed, so we cannot isolate linear memory.")
    rows = []
    for key, name in COLS:
        all_slots = effect["all"][key]
        lo, hi = all_slots["ci95"]
        values = [all_slots["mean"], all_slots["by_domain"]["en"], all_slots["by_domain"]["zh"],
                  effect["first"][key]["mean"], effect["later"][key]["mean"]]
        rows.append(name + " & " + rf"\({values[0]:+.5f}\,[{lo:+.5f}, {hi:+.5f}]\)"
                    + " & " + " & ".join(f"{x:+.4f}" for x in values[1:]) + r" \\")
    cells = "\n".join(rows)
    route = r["routes"]
    strength, cache = auxiliary(data)
    return rf"""\subsection{{Does the final reader use text farther than 262K?}}
\label{{app:opening}}
We used the 10B F2 weights for every view. The crop retained
the last 262,144 positions. The exchange replaced the first
258,048 positions of the 524,288-position input with those of a
partner in the same language. It kept a 4,096-position buffer
before the crop. At least 265,984 tokens intervene between every
replacement and the first prediction. All views score the same
final 256 positions. Cropping also resets positions, counts and
memory, while exchanging the opening preserves overall length.

\begin{{table*}}[t]
\caption{{Final F2 intervention on 40 packed development histories.
Values are nats per target. Positive values in the first two rows
favor the intact long view. Brackets give paired 95\% intervals.
The final columns split the 32 positions of each prediction block.}}
\label{{tab:opening}}
\centering
\footnotesize
\setlength{{\tabcolsep}}{{3.4pt}}
\begin{{tabular}}{{@{{}}lrrrrr@{{}}}}
\toprule
Contrast & All & English & Chinese & Slot 1 & Slots 2--32 \\
\midrule
{cells}
\bottomrule
\end{{tabular}}
\end{{table*}}

The criterion required strictly positive lower limits on both native
contrasts. {verdict} Resampling kept both directions of each exchange
together, with ten pairs per language in each of 10,000 draws.
The remaining rows are diagnostic. Neither language contains a
target with 262,144 prior tokens from the same source record.
These results concern prediction across packed records.

Of 320 blocks per view, the intact and exchanged readers selected
at least one page in the exchanged region on
{route['original']['exchanged']['blocks']} and {route['donated']['exchanged']['blocks']}
blocks, respectively. We also translated both crop addresses and
fixed their order before memory correction and exact reads.
We disabled direct copying separately. {control} All contrasts
use the same CPU BF16 backend. For the intact long view, the
CPU minus training GPU mean was {drift['cpu_minus_gpu']:+.7f} nats
with maximum absolute difference {drift['max_abs_per_history']:.7f}
per history.

\paragraph{{Influence of individual pairs.}}
In a post hoc check, {strength['native_joint_positive']} of 20 pairs
favored the intact view in both comparisons. Dropping a single
pair reversed both means together in one of the 20 deletions,
retaining equal weight for each language. The incremental effect
of the second query on the exchange contrast was positive in
{strength['effects']['live_feedback_identity']['positive']} pairs.
This secondary effect measures sensitivity to the opening.
The additional gain from length was
{interval(effect['all']['live_feedback_length'])} nats per target.

\paragraph{{An external index with fixed neural predictions.}}
Using the 262K scores, we applied the continuation predictor
described below with two available history lengths. The short
index retained the last 266,240 positions, including the buffer.
The running posterior over these two predictors reduced loss
relative to the neural scores alone by {interval(cache['over_base'])}
nats per target. Two separate comparisons were required for a
distant-history effect. The savings over the short index were
{interval(cache['over_buffer'])}, but savings over the dynamic
index with an exchanged opening were {interval(cache['swap'])}.
The exchange interval includes zero. The gain over a per-token
equal blend, {interval(cache['over_static'])}, also remains uncertain.
"""


def verify():
    need(sha256((BASE / SOURCE).read_bytes()).hexdigest() == PIN)
    need(ARTICLE.read_text() == render(observations()))


if __name__ == "__main__":
    print(render(observations()), end="")
