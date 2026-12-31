"""Isolate changes in decoder conditioning and additive pointer bias at fixed weights.

Use the original worker checkout for PYTHONPATH. All evaluations below are
development only. Extra passes used to isolate components are excluded from
serving-speed measurements.
"""

import argparse
from contextlib import contextmanager
from dataclasses import asdict
import json
from pathlib import Path
import runpy

import torch

from cycle_four import layout, campaign as c
from cycle_four.model import preset
from cycle_four.replay import TOKENS
from data import read, sha
from evaluation import development as dev
from evaluation.decision import paired
from evaluation.long_context import context_controls, digest
from ops import controller as ops
from training import audit, config

PIN = "b457a518c53ae94f348bb982093d28309fcd2ef0ed5f713af8e93ba999b1a92d"
base = runpy.run_path(str(ops.REPO / "scripts/icml2027-cycle-three-context.py"))
four = runpy.run_path(str(ops.REPO / "scripts/icml2027-cycle-three-interventions.py"))[
    "four"
]
MODES = ("live", "state_only", "bias_only", "neither")
MILESTONES = (128, 2048, 4096, 6144, 8834)


@contextmanager
def isolate(model, mode):
    """Hold pages and the committed prefix fixed. Intervene before decoding."""
    c.require(
        not model.training
        and not torch.is_grad_enabled()
        and mode in MODES
        and model.cfg.rounds == 2,
        "inference on a two-read model only",
    )
    if mode == "live":
        yield
        return

    def select(reader, inputs, result):
        c.require(
            len(inputs) == 8 and inputs[-1] is None and inputs[-2] is None,
            "unexpected reader invocation",
        )
        (plan, bias), *rest = result
        (first, prior), *_ = reader.forward(*inputs[:-1], rounds=1)
        return (
            (
                plan if mode == "state_only" else first,
                bias if mode == "bias_only" else prior,
            ),
            *rest,
        )

    handle = model.refiner.register_forward_hook(select)
    try:
        yield
    finally:
        handle.remove()


def load(private, pilot, arm, step):
    c.require(
        arm in ("F2", "H2")
        and step in MILESTONES
        and ops.git("rev-parse", "HEAD") == PIN,
        "wrong endpoint",
    )
    cfg = c.Recipe(**c.design(arm, 8834))
    out = private / "results" / cfg.id
    meta = audit.receipt(out, step)
    record = read(out / f"dev-{step}.json")
    c.require(
        meta["config"] == asdict(preset(arm))
        and meta["recipe"] == cfg.fixed()
        and meta["source"] == c.identity("research")
        and meta["world"] == record["world"] == 8
        and meta["inventory"] == config.INVENTORY
        and meta["tokens"] == TOKENS[step]
        and meta["release_sha256"] == sha(private / "release" / PIN / "files.sha256")
        and meta["seed"] == 42
        and meta["hours"] == record["hours"]
        and layout.cases(record) == layout.commitment(pilot),
        "changed development binding",
    )
    layout.summary(record)
    state = torch.load(
        out / f"step-{step:06d}.pt", map_location="cpu", mmap=True, weights_only=True
    )
    meta.pop("sha256")
    c.require(state["meta"] == meta, "inconsistent snapshot")
    with torch.device("meta"):
        model = cfg.build()
    model.load_state_dict(state["model"], strict=True, assign=True)
    return model.eval(), record


def text_controls(net, doc, domain, index):
    seed = int(digest([layout.VERSION, domain, index, "permutation"])[:8], 16)
    result = {}
    for mode, values in context_controls(doc, seed).items():
        seq = torch.tensor(values, dtype=torch.long).unsqueeze(0)
        if mode != "full":
            result[mode] = dev.score_suffix(net, seq)[0]["nll"]
            continue
        prefix = seq[:, : -dev.SUFFIX]
        carry = net.commit(prefix)
        for key in MODES:
            with isolate(net, key):
                reader = base["Suffix"](net, prefix, carry, {})
                row = dev.score_suffix(reader, seq, head_off=True)[0]
                result[key] = row["nll"]
                result[key + "_no_pointer"] = row["head_off_nll"]
        c.require(
            result["live_no_pointer"] == result["state_only_no_pointer"]
            and result["bias_only_no_pointer"] == result["neither_no_pointer"],
            "pointer leaked into base logits",
        )
    return result


def greedy(net, prefix, answer, forced, seed):
    carry = net.commit(prefix)
    result = {}
    for key in MODES:
        with isolate(net, key):
            y = four(net, carry, seed, {})
        result[key] = int(torch.equal(answer, y))
    for key, options in (
        ("no_memory", dict(no_memory=True)),
        ("no_pointer", dict(no_copy=True)),
        ("no_alignment", dict(no_alignment=True)),
        ("forced", dict(force=forced)),
    ):
        result[key] = int(torch.equal(four(net, carry, seed, options), answer))
    return result


@torch.inference_mode()
def evaluate(private, pilot, arm, step):
    net, record = load(private, pilot, arm, step)
    docs = layout._documents(pilot)
    ids, _ = layout._select(docs, layout._lengths(pilot))
    ref = {(r["domain"], r["id"]): r for r in record["rows"]}
    text, groups = [], []
    for d, domain in enumerate(dev.DOMAINS):
        for i, index in enumerate(ids[d]):
            doc = docs[d, index]
            r = ref[domain, i]
            c.require(
                r["source"] == dev._digest(doc)
                and r["suffix"] == dev._digest(doc[-dev.SUFFIX :]),
                "changed prediction targets",
            )
            with torch.autocast("cpu", dtype=torch.bfloat16):
                text.append(text_controls(net, doc, domain, i))
            groups.append(domain)
    c.require(
        len(text) == len(ref) == len(record["rows"]) == 236,
        "incomplete suffix coverage",
    )
    trials = {(r["domain"], r["id"]): r for r in record["trials"]}
    c.require(
        len(trials) == len(record["trials"]) == 40, "incomplete retrieval coverage"
    )
    counts = {}
    for d, language in enumerate(dev.DOMAINS[:2]):
        rows = []
        for j in range(20):
            ordinal = layout._ordinal(d, j)
            inputs, answers, pos = layout.probe(
                docs[d, layout.FIRST + j], 16384, ordinal, 4200 + 100 * d + ordinal
            )
            trial = trials[language, j]
            c.require(
                trial["source"] == dev._digest(inputs)
                and trial["gap"] == 16384 - 52 - pos,
                "changed retrieval case",
            )
            with torch.autocast("cpu", dtype=torch.bfloat16):
                rows.append(
                    greedy(
                        net,
                        torch.tensor(inputs[:1], dtype=torch.long),
                        torch.tensor(answers[:1], dtype=torch.long),
                        torch.tensor([[[pos // 16, -1]]]),
                        9000 + d * 20 + ordinal,
                    )
                )
        counts[language] = dict(
            n=20,
            exact={key: sum(row[key] for row in rows) for key in rows[0]},
            live_gpu_disagreements=sum(
                r["live"] != trials[language, j]["exact"] for j, r in enumerate(rows)
            ),
        )

    def gain(candidate, control):
        return paired(
            [[(row[candidate], row[control]) for row in text]], groups, relative=True
        )

    return dict(
        arm=arm,
        step=step,
        seed=42,
        precision="cpu-bf16",
        split="development",
        documents=len(text),
        live_gain={k: gain("live", k) for k in text[0] if k != "live"},
        state_gain_without_pointer=gain("live_no_pointer", "neither_no_pointer"),
        state_gain_at_first_bias=gain("state_only", "neither"),
        bias_gain_at_first_state=gain("bias_only", "neither"),
        retrieval=counts,
        promotion=False,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--private", type=Path, required=True)
    p.add_argument("--pilot", type=Path, required=True)
    p.add_argument("--arm", choices=("F2", "H2"), required=True)
    p.add_argument("--step", type=int, choices=MILESTONES, required=True)
    args = p.parse_args()
    print(
        json.dumps(
            evaluate(args.private, args.pilot, args.arm, args.step),
            allow_nan=False,
            sort_keys=True,
        )
    )
