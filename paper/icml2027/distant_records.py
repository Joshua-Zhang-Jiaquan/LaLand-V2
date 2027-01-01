"""Rebuild the two-source history contrasts from public per-source loss levels."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INPUTS = ROOT.parents[1] / "experiments/icml2027"
TEX = ROOT / "results/distant.tex"
DESIGN = "588500cf040ea5697c47abcef3a35a6b4a959cee1a537b0c59b7b5faadcad0ab"
ROSTER, AUDIT = "source_262/roster.json", "source_262/inputs.json"
EARLY, PRIMARY = 11394, 11650
STUDY = {s: f"source_262/evidence/step-{s}.json" for s in (EARLY, PRIMARY)}
SOURCES = {
    ROSTER: "fb088ec0d97618d298d6143927d3ad6a2fe4b7a05387af04622338a5264c166b",
    AUDIT: "ed6ff3682f05a9670592a69f6e9955964a1a1d32ebdd1bdb6083af64df8eb324",
    STUDY[EARLY]: "14d2be454804f9a13100be0579aa225e29ecfc0435c05de661b623a90fd4b030",
    STUDY[PRIMARY]: "8fd64ff3d5ee8f2bb31e89008a159c6d44dac202880ccafe7d8bba1d0759a918",
}
# Some training tables also cite these receipts. Count each path once in the paper.
BOUNDARIES = {
    "boundary_snapshot/evidence/" + name + ".json": pin
    for name, pin in {
        "F1-11394": "d3a2ee93436ec390ea415bbd02f22b8f9b8cf77bee0f17934768af2248fed522",
        "F2-11394": "fe1771534cf94e7030c0ba689aabf164f032f64ac141c31b52cd8e2673f95ae2",
        "F1-11650": "80638546077e02cbd4b681636d75250d03f12bac88c60522ae065aed1477c5dc",
        "F2-11650": "52421238a8b26aaef92d60b05bcb4845a1b5ec27eeacf219faeadd31c4c11f9d",
    }.items()
}
SHORT, TARGET = 262144, 256
VIEWS = ("full", "short", "exchanged")
EFFECTS = ("length", "exchange")
TRAINING = dict(split="training", eligible_for_selection=False, cross_domain=True)


def need(condition):
    if not condition:
        raise ValueError("inconsistent two-source training evidence")


def encoded(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def fields(row, **expected):
    need(encoded({k: row.get(k) for k in expected}) == encoded(expected))


def load():
    data = {}
    need(sha256((INPUTS / "source_262/DESIGN.md").read_bytes()).hexdigest() == DESIGN)
    for path, pin in (SOURCES | BOUNDARIES).items():
        raw = (INPUTS / path).read_bytes()
        need(sha256(raw).hexdigest() == pin)
        data[path] = json.loads(raw)
    return data


def geometry(roster, audit):
    fields(
        roster, **TRAINING, study=DESIGN, eligible=True, candidates=2, seed=42,
        source_lengths=[268511, 323835], steps=[EARLY, PRIMARY],
        condition_failures=dict(shared_identity=False, earlier_overlap=False, length_failure=False),
    )
    # The shorter source has at least one 4,096-token tile to spare.
    spare = min(roster["source_lengths"]) - SHORT
    need(spare >= 4096)
    full = SHORT + 4096 * max(1, spare // 8192)
    exchanged = full - SHORT - TARGET
    last = min((n - full) // TARGET for n in roster["source_lengths"])
    need(last >= 3)
    offsets = [i * last // 3 for i in range(4)]
    targets = 2 * len(offsets) * TARGET
    first = full - TARGET  # Zero-based first target index.
    nearest = first - (exchanged - 1)
    fields(
        roster, target_count=targets,
        windows=dict(short=SHORT, full=full, exchange=exchanged, offsets=offsets),
    )
    fields(
        audit, **TRAINING, roster=SOURCES[ROSTER], min_distance=nearest, target_count=targets,
        parents=2, windows_per_parent=4, short=SHORT, full=full, exchanged=exchanged,
    )
    return full, exchanged, nearest, first


def evidence(data, step, full, exchanged, nearest):
    item = data[STUDY[step]]
    common = dict(**TRAINING, targets=2 * 4 * TARGET, windows_per_parent=4)
    fields(
        item, **common, seed=42, step=step, primary=step == PRIMARY, distinct_parents=2,
        study=DESIGN, inputs=SOURCES[AUDIT], schema="intact-sources-study-v1",
        short=SHORT, full=full, exchanged=exchanged, minimum_distance=nearest,
    )
    width, positions = (131072, 7852516352) if step == EARLY else (262144, 8926258176)
    # Three views, eight windows, plus a second prefill for the first window per source.
    committed = (8 + 2) * (SHORT + 2 * full - 3 * TARGET)
    for arm, run in zip(("F1", "F2"), item["eligibility"], strict=True):
        name = f"boundary_snapshot/evidence/{arm}-{step}.json"
        anchor = data[name]
        fields(
            anchor, arm=arm, step=step, width=width, seed=42, reported_gate=True,
            positions=positions, checkpoint=run["checkpoint"],
        )
        need(("extra" in anchor["sidecars"]) == (step == PRIMARY))
        # Direct and future-label checks, plus alternate first-query replay for F2.
        calls = 8 * 3 + 2 * 2 * 3
        if arm == "F2":
            calls = 2 * calls + 2 * 3
        fields(
            run, arm=arm, boundary=BOUNDARIES[name], positions=positions,
            work=dict(
                committed=committed, decodes=calls, tiles=4 * calls, vocab_rows=TARGET * calls
            ),
        )
    obs = item["observations"]
    fields(obs, **common, parents=2, targets_per_parent=4 * TARGET)
    return obs


def signs(row, comparison):
    keys = (*EFFECTS, "full") if comparison else EFFECTS
    polarities = {
        k: {s: (v > 0) - (v < 0) for s, v in row[k].items()} for k in keys
    }
    both = {s: all(row[k][s] > 0 for k in EFFECTS) for s in ("A", "B")}
    return dict(**polarities, both_positive=both, both_on_each=all(both.values()))


def rebuild(obs):
    """Take only the 36 source-level losses as primitives at one checkpoint."""
    scores, flags = {}, {}
    for pointer in ("on", "off"):
        rows = {}
        for reader in ("F1", "F2", "F2_first"):
            row = {}
            for view in VIEWS:
                cell = obs["scores"][pointer][reader][view]
                a, b = cell["A"], cell["B"]
                need(all(type(v) is float and isfinite(v) and v >= 0 for v in (a, b)))
                row[view] = dict(A=a, B=b, mean=(a + b) / 2)
            for key, view in zip(EFFECTS, VIEWS[1:], strict=True):
                row[key] = {s: v - row["full"][s] for s, v in row[view].items()}
            rows[reader] = row
        for name, control in (("F2_vs_F1", "F1"), ("F2_vs_first", "F2_first")):
            # Positive loss reductions and positive interactions both favor F2.
            rows[name] = {}
            for key in (*VIEWS, *EFFECTS):
                lhs, rhs = (control, "F2") if key in VIEWS else ("F2", control)
                rows[name][key] = {
                    s: v - rows[rhs][key][s] for s, v in rows[lhs][key].items()
                }
        scores[pointer] = rows
        flags[pointer] = {k: signs(v, "_vs_" in k) for k, v in rows.items()}
    # Exact for these pinned inputs, including both source means and all signs.
    fields(obs, scores=scores, signs=flags)
    return scores, flags


def render(data):
    pins = SOURCES | BOUNDARIES
    need(data.keys() == pins.keys())
    for path, pin in pins.items():
        need(sha256(encoded(data[path])).hexdigest() == pin)
    full, exchanged, nearest, first = geometry(data[ROSTER], data[AUDIT])
    need(data[STUDY[EARLY]]["implementation"] == data[STUDY[PRIMARY]]["implementation"])
    for field in ("decision", "receipt", "checkpoint", "report"):
        need(len({r[field] for p in STUDY.values() for r in data[p]["eligibility"]}) == 4)
    early, _ = rebuild(evidence(data, EARLY, full, exchanged, nearest))
    now, flags = rebuild(evidence(data, PRIMARY, full, exchanged, nearest))
    primary = now["on"]["F2"]
    gain = now["on"]["F2_vs_first"]
    need(all(primary["length"][s] < 0 and now["off"]["F2"]["length"][s] < 0 for s in "AB"))
    need(not flags["on"]["F2"]["both_on_each"] and gain["exchange"]["A"] < 0)
    need(not flags["on"]["F2_vs_first"]["both_on_each"])
    need(flags["off"]["F2_vs_first"]["both_on_each"])

    lines = []
    for label, row in (
        ("F2 early", early["on"]["F2"]),
        ("F2", primary),
        ("First only", now["on"]["F2_first"]),
        ("Copy off", now["off"]["F2"]),
        ("Both off", now["off"]["F2_first"]),
        ("F1", now["on"]["F1"]),
    ):
        for s in "AB":
            values = [label if s == "A" else "", s]
            values += [f"{row[k][s]:.5f}" for k in VIEWS]
            values += [rf"\({1000 * row[k][s]:+.3f}\)" for k in EFFECTS]
            lines.append(" & ".join(values) + r" \\")
    table = "\n".join(lines)
    return rf"""\subsection{{An intact opening beyond 262,144 tokens}}
We scored two training sources scheduled for later updates.
Each contributed four overlapping histories with disjoint
{TARGET}-token targets. The full view processed {full:,} positions
including targets. Short kept the last {SHORT:,} positions.
Swap replaced the first {exchanged:,} tokens with the other source's
opening, {nearest:,} to {first:,} tokens before the first target.
The sources come from different domains, so a topic shift could
affect the swap comparison.

\begin{{table}}[!ht]
\caption{{CPU BF16 loss in nats per target, by source.
\(S\) and \(X\) give Short and Swap minus Full in thousandths
of a nat. Positive values favor Full. Early uses step {EARLY:,}.
All other rows use step {PRIMARY:,}. First only disables F2's second
query. Copy off disables its direct pointer. Both off combines
these interventions. F1 trained separately.}}
\label{{tab:distant}}
\centering
\footnotesize
\setlength{{\tabcolsep}}{{2.4pt}}
\begin{{tabular}}{{@{{}}llrrrrr@{{}}}}
\toprule
Reader & Source & Full & Short & Swap & \(S\) & \(X\) \\
\midrule
{table}
\bottomrule
\end{{tabular}}
\end{{table}}

The primary F2 comparison at {PRIMARY:,} required positive \(S\)
and \(X\) on each source (Table~\ref{{tab:distant}}). Full had higher
loss than Short on both. The two contrasts averaged
\({1000 * primary['length']['mean']:+.3f}\) and
\({1000 * primary['exchange']['mean']:+.3f}\) in table units.
Adding the second query changed \(X\) by
\({1000 * gain['exchange']['A']:+.3f}\) on A and
\({1000 * gain['exchange']['B']:+.3f}\) on B.
With copying disabled, the second query improved both contrasts
on both sources. \(S\) stayed negative on each. Small changes may
depend on precision. Two training sources cannot establish a
population effect.
"""


def verify():
    need(TEX.read_text() == render(load()))


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("--render", action="store_true")
    if cli.parse_args().render:
        TEX.write_text(render(load()))
    verify()
