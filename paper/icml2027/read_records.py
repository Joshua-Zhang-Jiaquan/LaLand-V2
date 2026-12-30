"""Recompute two read interventions and the two-update weight-sharing comparison."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import math
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SCREENS = REPO / "results/icml2027/screens"
TIED = "s21-local-s42.json"
UNTIED = "s33-untied-s42.json"
TEXT = "read-horizon.json"
SINGLE = "direct-match-generation.json"
PAIRED = "paired.json"
SOURCES = {
    TIED: "fd66bcdabe340f12996b75b377bc8a81b109dd2b0b663c077e64c69a8fd1a31a",
    UNTIED: "bc833ee665187588eda6499ff9536c03fbdfd4358db03a4daeef3c452368af75",
    TEXT: "1b87af6de0804e7d14c884fb6037464f584dfe57722362ea01441e9cd2c20165",
    SINGLE: "ecd54d6e1bd086657171eeca79881f8160753c6ace9c3f12c184ba7c92050b31",
    # The rest of the running table grows as additional arms exit.
    PAIRED: "951406e6112296511bea64ea6240be3169b27a1477b19996a0f1a8cd4bec6eee",
}
NEW = set(SOURCES) - {TIED}
ARMS = ["lexical_neural", "joint", "local", "singleton"]
ROWS = ("FF", "RF", "FR", "RR", "S")


def need(ok):
    if not ok:
        raise ValueError("inconsistent reader comparison")


def load():
    sys.path.insert(0, str(REPO / "experiments/icml2027"))
    try:
        from horizon_results import review
        from direct_results import answers

        review.published(SOURCES[TEXT])
        answers.review()
    finally:
        sys.path.pop(0)
    out = {}
    for k, h in SOURCES.items():
        b = (SCREENS / k).read_bytes()
        if k == PAIRED:
            panel = json.loads(b)
            need(
                panel["split"] == "development"
                and panel["step"] == 512
                and panel["seed"] == 42
                and panel["positions"] == 268435456
                and panel["bootstrap"]["draws"] == 10000
                and panel["bootstrap"]["unit"] == "document"
            )
            x, y = (panel["runs"][s] for s in ("21", "33"))
            need(
                (x["report"], y["report"]) == (SOURCES[TIED], SOURCES[UNTIED])
                and all(x[r] == y[r] for r in ("data", "screen", "step"))
            )
            b = json.dumps(panel["contrasts"]["33-21"], sort_keys=True, allow_nan=False).encode()
        need(sha256(b).hexdigest() == h)
        out[k] = json.loads(b)
    return out


def point(r, expected, *, scale=1, digits=4):
    actual = r["estimate"]
    a, b = r["ci95"]
    need(
        math.isclose(expected, actual, abs_tol=1e-10, rel_tol=0)
        and a <= b
        and all(math.isfinite(k * scale) for k in (actual, a, b))
    )
    return f"{scale*actual:.{digits}f} [{scale*a:.{digits}f}, {scale*b:.{digits}f}]"


def sharing(d):
    a, b = d[TIED], d[UNTIED]
    for v in (a, b):
        need(
            v["step"] == 512
            and v["positions"] == 268435456
            and v["seed"] == 42
            and v["recipe"]["architecture"]["rounds"] == 2
            and v["split"] == "development"
            and v["status"] == "complete"
            and v["intervals"][-1]["last"] == 512
        )
    need(
        dict(a["recipe"]["architecture"], tied=False) == b["recipe"]["architecture"]
        and a["recipe"]["architecture"].get("tied", True) is True
    )
    da, db = (x["intervals"][-1]["development"] for x in (a, b))
    u, v = (x["linked"]["overall"]["learned"] for x in (da, db))
    paired = d[PAIRED]
    diff = point(paired["language"]["long_nll"], db["causal"] - da["causal"])
    linked = point(paired["linked"]["learned_causal_nll"], v["causal_nll"] - u["causal_nll"])
    decrease = point(
        paired["linked"]["learned_exact"], v["exact"] - u["exact"], scale=100, digits=2
    )
    need(db["causal"] > da["causal"] and v["exact"] < u["exact"] and b["params"] > a["params"])
    return rf"""\paragraph{{Sharing the two update maps.}}
We compared the local two-update model with an independently trained
variant at the same exposure. Giving each update its own weights added
{b['params']-a['params']:,} parameters. The resulting model had a 16K text
loss of {db['causal']:.4f} compared with {da['causal']:.4f} for the shared model.
The untied minus shared differences were {diff} nats per text
token and {linked} nats per linked answer token. Exact linked
recovery changed from {round(512*u['exact'])} to {round(512*v['exact'])}
of 512, a difference of {decrease} percentage points. These
pointwise 95\% intervals cover paired document variation at a single
training seed. Parameter counts and initialization can both differ.
"""


def horizon(d):
    report = d[TEXT]
    r = report["results"]
    need(
        r["primary"] == "FF_minus_RF"
        and r["draws"] == 10000
        and report["source"]["eligible_for_nomination"] is False
    )
    g = r["overall"]
    v = g["cells"]
    delta = g["contrasts"]
    need((g["documents"], g["blocks"], g["tokens"]) == (256, 2048, 65536))
    names = ("Full", "Recent state", "Recent search", "Both recent", "Separate 4K")
    lines = []
    for k, label in zip(ROWS, names, strict=True):
        nll = v[k]["estimate"]
        ref = v["FF"]["estimate"]
        if k == "FF":
            effect = count = "---"
        else:
            row = delta["FF_minus_" + k]
            need(row["wins"] + row["ties"] + row["losses"] == g["documents"])
            effect = point(row, ref - nll, digits=5)
            count = f"{row['wins']}/{row['losses']}/{row['ties']}"
        lines.append(rf"{label} & {nll:.5f} & {effect} & {count} \\")
    table = "\n".join(lines)
    c = g["counts"]
    need(
        c["changed_blocks"] == c["far_blocks"]
        and c["lost_far_slots"] == c["far_slots"]
        and c["changed_without_far_blocks"] == 0
    )
    overlap = point(
        delta["interaction"],
        v["FF"]["estimate"] - v["RF"]["estimate"] - v["FR"]["estimate"] + v["RR"]["estimate"],
        digits=5,
    )
    return rf"""\paragraph{{Which parts of the prefix help ordinary prediction?}}
We crossed two interventions on the original lexical checkpoint.
We kept the 16K encoding and absolute positions fixed. The recent
state uses writes from the final 4K span, removes exact pages only
when they contributed to that sum, and adjusts the count accordingly.
The recent search admits only pages from the same span. With the
full search, a recent state still permits distant exact reads. The
last row of Table~\ref{{tab:readspan}} separately encodes the shorter input.

\begin{{table}}[!ht]
\caption{{Causal prediction on identical suffixes from 256 documents.
Gain is full minus intervened loss in nats per token. Intervals are
pointwise 95\% paired document intervals. Counts give documents
with better, worse or tied loss relative to the full read.}}
\label{{tab:readspan}}
\centering
\footnotesize
\begin{{tabular}}{{lrrr}}
\toprule
Read & Loss & Gain [95\% interval] & Better/worse/tied \\
\midrule
{table}
\bottomrule
\end{{tabular}}
\end{{table}}

Shortening the additive read improved mean loss while leaving the
selected pair fixed. Shortening the page search changed
{c['changed_blocks']:,} of {g['blocks']:,} blocks, removing
{c['lost_far_slots']:,} distant page slots. Adding the two separate gains
overstates their combined effect by {overlap} nats per token.
This panel cannot determine whether losing access to distant bindings
is acceptable for a retrieval task.
"""


def single(d):
    report = d[SINGLE]
    r = report["results"]
    need(
        r["column_order"] == ARMS
        and r["generation_component_passed"] is True
        and report["source"]["eligible_for_nomination"] is False
    )
    keys = r["single"]
    linked = r["linked"]["overall"]
    net = keys["net"]["metrics"]["net_exact"]["contrasts"]["singleton_minus_joint"]
    cols = [
        keys[k]["counts"]["total"]
        for k in ("original", "removed", "source_shift", "latest", "unrelated")
    ]
    cols.append(linked["counts"]["total"])
    need(len(cols) == 6 and all(len(c) == 4 for c in cols) and cols[1] == [0] * 4)
    gain = point(net, (cols[0][3] - cols[0][1]) / 40, scale=100, digits=1)
    need(linked["counts"]["changes"]["singleton_minus_joint"] == dict(losses=0, ties=512, wins=0))
    loss = linked["metrics"]["causal_nll"]
    effect = point(
        loss["contrasts"]["singleton_minus_joint"],
        loss["cells"]["singleton"]["estimate"] - loss["cells"]["joint"]["estimate"],
    )
    lines = []
    for i, name in enumerate(("Lexical", "Joint", "Local fallback", "Singleton fallback")):
        lines.append(" & ".join([name] + [str(c[i]) for c in cols]) + r" \\")
    table = "\n".join(lines)
    return rf"""\paragraph{{Fallback after a declined joint lookup.}}
When the joint rule declines, a local fallback mixes in IDs on the
lexical pair if a unique longest match to the visible page has at
least four distinct adjacent pairs and its next four IDs agree
with the fixed pointer. A stricter fallback additionally requires
each matching bigram bucket to occur on only one historical page.
We recombined the recorded outcomes on the existing development
prompts (Table~\ref{{tab:decline}}).

\begin{{table}}[!ht]
\caption{{Exact recovery under fallback rules. The five binding columns
each use 40 cases. Shift moves the source within its page. Latest
requests the new value. Other requests an unrelated key.
The linked column uses 512 questions.}}
\label{{tab:decline}}
\centering
\footnotesize
\begin{{tabular}}{{lrrrrrr}}
\toprule
Rule & Intact & Removed & Shift & Latest & Other & Linked \\
\midrule
{table}
\bottomrule
\end{{tabular}}
\end{{table}}

Relative to the joint rule, the singleton condition improved intact
minus removed recovery by {gain} percentage points. All 512
linked exact indicators were unchanged. Linked loss changed by
{effect} nats per token. The large single-key gain uses previously
examined layouts. The table does not establish an improvement on
new documents or an acceptable cost on ordinary language.
"""


def artifacts():
    data = load()
    return {"sharing": sharing(data), "readspan": horizon(data), "decline": single(data)}


def verify(render=False):
    for name, content in artifacts().items():
        path = HERE / "results" / (name + ".tex")
        if render:
            path.write_text(content)
        need(path.read_text() == content)


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("--render", action="store_true")
    verify(cli.parse_args().render)
