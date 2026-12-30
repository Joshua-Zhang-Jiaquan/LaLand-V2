"""Paired natural-text controls on cycle three development data only."""

import argparse
import json
from pathlib import Path
import runpy

import torch

from cycle_three import layout
from cycle_three.campaign import Recipe, design, require
from evaluation import development as dev
from evaluation.decision import paired
from evaluation.long_context import context_controls, digest


class Suffix:
    """Use an identical committed prefix for interventions during prediction."""

    def __init__(self, net, prefix, state, options):
        self.net = net
        self.prefix = prefix
        self.state = state
        self.options = options

    def __getattr__(self, key):
        return getattr(self.net, key)

    def commit(self, tokens):
        require(torch.equal(tokens, self.prefix), "changed prefill")
        return self.state

    def prepare(self, *args, **kwargs):
        return self.net.prepare(*args, **kwargs, diagnostics=self.options.copy())


def measurements(net, doc, domain, index):
    seed = int(digest([layout.VERSION, domain, index, "permutation"])[:8], 16)
    modes = context_controls(doc, seed)
    scores = {}
    for mode in ("short", "shuffled", "full"):
        seq = torch.tensor(modes[mode], dtype=torch.long).unsqueeze(0)
        if mode != "full":
            scores[mode] = dev.score_suffix(net, seq)[0]["nll"]
            continue
        prefix = seq[:, :-dev.SUFFIX]
        state = net.commit(prefix)
        for key, options in (
            ("full", {}),
            ("no_feedback", {"no_feedback": True}),
            ("no_alignment", {"no_alignment": True}),
        ):
            reader = Suffix(net, prefix, state, options)
            scores[key] = dev.score_suffix(reader, seq, head_off=key == "full")[0]
        scores["no_pointer"] = scores["full"]["head_off_nll"]
        for key in ("full", "no_feedback", "no_alignment"):
            scores[key] = scores[key]["nll"]
    return scores


@torch.inference_mode()
def evaluate(private, pilot, arm, steps):
    load = runpy.run_path(str(Path(__file__).with_name("icml2027-cycle-three-interventions.py")))[
        "load"
    ]
    model, record = load(private, pilot, Recipe(**design(arm, steps)))
    expected = {(r["domain"], r["id"]): r for r in record["rows"]}
    docs = layout._documents(pilot)
    ids, _ = layout._select(docs, layout._lengths(pilot))
    rows, domains = [], []
    for d, domain in enumerate(dev.DOMAINS):
        for i, index in enumerate(ids[d]):
            doc = docs[d, index]
            r = expected[domain, i]
            require(
                r["source"] == dev._digest(doc) and r["suffix"] == dev._digest(doc[-dev.SUFFIX:]),
                "panel changed",
            )
            with torch.autocast("cpu", dtype=torch.bfloat16):
                row = measurements(model, doc, domain, i)
            rows.append(row)
            domains.append(domain)
    require(len(rows) == len(expected) == len(record["rows"]), "incomplete panel")
    return dict(
        arm=arm,
        steps=steps,
        documents=len(rows),
        split="development",
        seed=42,
        precision="cpu-bf16",
        full_gain={
            key: paired([[(r["full"], r[key]) for r in rows]], domains, relative=True)
            for key in rows[0]
            if key != "full"
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("private", "pilot"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--steps", type=int, choices=[512, 2048], required=True)
    print(json.dumps(evaluate(**vars(parser.parse_args())), indent=2, allow_nan=False))
