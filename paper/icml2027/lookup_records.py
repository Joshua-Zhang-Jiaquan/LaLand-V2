"""Short aggregate-only account of the frozen lookup on the shared development packet."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HERE = ROOT.parents[1] / "experiments/icml2027/signature_dev"
TEX = ROOT / "results/lookup.tex"
SOURCES = {"generation.json": "411b199bd935257cc879839c435e3d2da9d7579a311f4ecc7c176b0e1aa060a5"}
DESIGN = "dd805aef34dd728f09a724d4e8ffd36e4117abd54e99624bc63755a871d11d44"


def need(value, reason):
    if not value:
        raise ValueError(reason)


def load():
    raw = (HERE / "generation.json").read_bytes()
    need(
        sha256(raw).hexdigest() == SOURCES["generation.json"]
        and sha256((HERE / "DESIGN.md").read_bytes()).hexdigest() == DESIGN,
        "altered receipt",
    )
    return json.loads(raw)


def render(record):
    source = record["source"]
    need(
        source["paired_sha256"]
        == "c0b200d264ef302eb4fe0ecbd498e6c467655c418eb33d6d13123449dfc1d30c"
        and source["design"] == DESIGN
        and source["training_sha256"]
        == "2edc5a4d59dcfa3e79c4f9da8cf9c77dd6d7db6235d56f22238ca1baf2aad47e"
        and source["family"] == "generation"
        and source["split"] == "development"
        and source["eligible_for_nomination"] is False
        and source["exploratory"] is True
        and source["scheduled_training"] is False
        and source["draws"] == 10000,
        "incorrect comparison scope",
    )
    data = record["results"]
    q = data["totals"]["linked"]
    other = data["totals"]["single"]
    accepted = q["lookup"]
    patterns = data["coverage"]["linked"]["lookup"]
    need(
        q["queries"] == 512
        and other["queries"] == 240
        and q["affine"] == other["affine"] == 0
        and q["affine_exact"] == q["neural_exact"]
        and q["lookup_correct_address"] == patterns["seen"] == patterns["accepted"] == accepted
        and q["lookup_wrong_address"] == 0
        and 0 < patterns["distinct"] <= accepted,
        "wrong coverage",
    )
    gain = q["lookup_exact"] - q["neural_exact"]
    terms = {k: s["lookup_exact"] - s["neural_exact"] for k, s in data["tasks"].items()}
    need(
        gain == sum(terms.values()) == q["lookup_minus_neural_wins"]
        and gain > 0
        and q["lookup_minus_neural_losses"] == 0
        and terms["math"] == terms["span"] == 0
        and q["always_exact"] > q["lookup_exact"],
        "wrong gain",
    )
    contrasts = data["linked"]["overall"]["metrics"]["exact"]["contrasts"]
    result = contrasts["lookup_minus_affine"]
    interval = result["ci95"]
    need(
        result == contrasts["lookup_minus_neural"]
        and result["estimate"] == gain / 512
        and 0 < interval[0] < gain / 512 < interval[1],
        "wrong estimate",
    )
    trials = data["conditions"]
    score = trials["original"]["lookup_exact"]
    need(
        other["lookup"] == trials["latest"]["lookup"] > 0
        and all(v["lookup"] == 0 for k, v in trials.items() if k != "latest")
        and trials["original"]["queries"] == 40
        and score == trials["original"]["neural_exact"]
        and trials["original"]["always_exact"] == 40
        and trials["removed"]["lookup_exact"] == trials["removed"]["always_exact"] == 0,
        "wrong key recovery",
    )
    return rf"""\paragraph{{When selective copying helps.}}
In a separate development replay we froze both rules from the repeated-pattern
experiment in Appendix~\ref{{app:address}}. Each block decision selected one of
the two complete recorded outcomes on the protected pair. Earlier blocks
remained clean. The refitted affine rule never enabled copying. The table
accepted {accepted} linked queries from {patterns['distinct']} patterns seen during fitting.
Every accepted address proposed the correct scored IDs. Generated exact recovery
rose from {q['neural_exact']} to {q['lookup_exact']} of 512, a gain of {100*gain/512:.2f}
percentage points [{100*interval[0]:.2f}, {100*interval[1]:.2f}] over either the
affine rule or the neural reader alone. Of the {gain} gains, {terms['related']} were
on related keys and {terms['update']} on updates. There were no regressions against
the neural reader. Always mixing reached {q['always_exact']} of 512.

Across six presentations of 40 single-key trials, all {other['lookup']} table
activations occurred on the latest-value presentation. Net original recovery
stayed at {score} of 40, compared with 40 of 40 when always mixing. The
concentration of gains on familiar patterns limits conclusions about new
layouts. The answer results alone do not establish a reduction in ordinary
language loss.
"""


def verify():
    text = render(load())
    need(TEX.read_text() == text, "stale lookup insert")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--render", action="store_true")
    if parser.parse_args().render:
        TEX.write_text(render(load()))
    verify()
