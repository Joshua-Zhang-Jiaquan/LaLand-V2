"""Run parameter, forward/backward and stream capacity checks without downloading data."""

import argparse
import json
import math
from copy import deepcopy
from pathlib import Path

import torch

from .config import recipe
from .data import Corpus
from .evaluate import finite
from .model import LaLand, Stream
from .objective import backward_example, plan
from .packing import Example, Sampler, unique_evidence
from .release import (
    check_data,
    check_linked_coverage,
    fallback_caps,
    identity,
    requested_positions,
    validate_packing,
)
from .schedule import allocate
from .train import optimizer_for, preflight


def counts(size):
    config = recipe(size)
    with torch.device("meta"):
        m = LaLand(config)
    values = {k: sum(p.numel() for p in module.parameters()) for k, module in m.named_children()}
    values["backbone_tied"] = values.pop("backbone")
    values["total"] = sum(values.values())
    if size == "1b" and values != config["parameters"]:
        raise ValueError(values)
    return values


def smoke(size, device):
    config = recipe(size)
    model = LaLand(config).to(device)
    x = torch.randint(config["backbone"]["vocab"], (1, 32), device=device)
    s = Stream()
    with torch.autocast(device.type, dtype=torch.bfloat16):
        model.commit(x, s)
        logits = model.logits(model.sample(model.condition(s)))
        loss = torch.nn.functional.cross_entropy(logits[0], x[0, -16:])
    loss.backward()
    if not torch.isfinite(loss) or not all(
        torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None
    ):
        raise FloatingPointError("Nonfinite smoke check")
    print("Random-input BF16 forward and backward passed", size, list(logits.shape))


@torch.inference_mode()
def capacity(device):
    c = recipe("tiny")
    for k in (
        "archive_pages",
        "recent_capacity",
        "recent_retained_min_when_full",
        "archive_top_pages",
    ):
        c["history"][k] = recipe()["history"][k]
    model = LaLand(c).eval().to(device)
    s = model.prefill(torch.randint(512, (1, 1048576), device=device), chunk=4096)
    h = s.history
    assert finite(s) and h.total_pages == 8188 and h.recent.size(1) == 32
    assert model.condition(s).selected.size(1) == 8
    model.prefill(torch.randint(512, (1, 640), device=device), s)
    assert h.page_index(0) is None and h.page_index(128) == 0 and h.keys.size(1) == 8192
    print("Passed 1,048,576 tokens and FIFO rollover at reduced width")


def mixed_smoke(corpus, size, device):
    """One independent foundation update including all sources and intact QA masks."""
    c = recipe(size)
    c["backbone"]["vocab"] = corpus.manifest["vocab"]
    examples = []
    sources = {}
    for src in c["training"]["data"]["quota_tokens"]:
        qa = src.startswith("qa_")
        doc = None
        for idx in range(256):
            doc = corpus.get(src, "train", idx)
            if not doc or not qa or len(doc["ids"]) <= 16384:
                break
        if not doc or (qa and len(doc["ids"]) > 16384):
            raise ValueError(f"Need one usable train example from {src}")
        ex = Example()
        ex.add(doc, end=None if qa else 256)
        active = sum(ex.mask[1:])
        if not active or (qa and active == len(ex.ids) - 1):
            raise ValueError(f"Invalid source mask for {src}")
        examples.append(ex)
        sources[src] = dict(inputs=len(ex.ids), labels=active)
    model = LaLand(c).to(device)
    optimizer = optimizer_for(model)
    row = next(allocate(c, 65536))
    for group in optimizer.param_groups:
        group["lr"] = float(row["backbone_lr"]) if group["base"] else 0.0
    tasks, totals = plan(examples, row, c, "full")
    for src, task in zip(sources, tasks):
        sums = backward_example(model, None, task, totals, 2048, device.type == "cuda")
        nll = float(sums["ar"]) / sources[src]["labels"]
        if not math.isfinite(nll):
            raise FloatingPointError(src)
        sources[src]["nll"] = nll
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    if norm <= 0:
        raise ValueError("Inactive mixed-source optimizer step")
    optimizer.step()
    return dict(size=size, grad_norm=float(norm), sources=sources)


def replay_packing(corpus, config, cap):
    """Share the exact sampler prefix up to the first differing stage of each cap."""
    training = config["training"]
    sampler = Sampler(corpus, training)
    alternatives = fallback_caps(cap)
    snapshots = {}

    def replay(current, limit, first=1):
        demand = requested_positions(limit)
        for row in allocate(config, limit):
            if row["step"] < first:
                continue
            stage = row["stage"]
            if limit == cap and alternatives and row["local_step"] == 1 and stage in ("D", "E"):
                snapshots[stage] = (row["step"], current.state())
            current.batch(row)
            if row["linked_streams"]:
                check_linked_coverage(limit, demand, current.shortfalls())
        return dict(
            complete=True,
            identity=identity(corpus, limit),
            inputs=current.used,
            labels=current.labels,
            linked=current.linked,
            linked_shortfalls=current.shortfalls(),
        )

    report = replay(sampler, cap)
    report["fallbacks"] = {}
    for limit in alternatives:
        # The 524288 schedule changes only E. The other two first differ in D.
        first, state = snapshots["E" if limit == 524288 else "D"]
        branch = Sampler(corpus, training, deepcopy(state))
        report["fallbacks"][str(limit)] = replay(branch, limit, first)
    return report


def packing_audit(corpus, cap=1048576, complete=False):
    """Replay the whole schedule or independently sample one maximal batch per stage."""
    c = recipe()
    training = c["training"]
    if complete:
        preflight(dict(c, sanity=False), corpus, corpus.root, cap)
        check_data(corpus.manifest)
        result = replay_packing(corpus, c, cap)
        validate_packing(result, identity(corpus, cap))
        return result
    selected = {}
    for row in allocate(c, cap):
        stage = row["stage"]
        # An isolated batch cannot be used for a stage-end reconciliation.
        if stage in selected and selected[stage]["context"] >= row["context"]:
            continue
        selected[stage] = row
    result = {}
    for stage, row in selected.items():
        # The same underlying train split can be used across independent packing probes.
        sampler = Sampler(corpus, training)
        examples = sampler.batch(dict(row, local_step=1))
        if sum(len(e.ids) for e in examples) != row["inputs"]:
            raise ValueError(f"Position mismatch in stage {stage}")
        links = [e for e in examples if e.answers]
        if len(links) != row["linked_streams"] or not all(
            e.task == "math" or unique_evidence(e) for e in links
        ):
            raise ValueError(f"Unverified linked context in stage {stage}")
        if any(
            not e.mask[p] or not all(0 <= i < p for i in refs)
            for e in links
            for p, refs in e.answers.items()
        ):
            raise ValueError(f"Invalid evidence in stage {stage}")
        inputs = sampler.used[stage]
        labels = sampler.labels[stage]
        if sum(labels.values()) != sum(sum(e.mask[1:]) for e in examples):
            raise ValueError(f"Incorrect active label count in stage {stage}")
        missing = [
            k for k, n in sampler.stages[stage]["quota_tokens"].items() if n and not inputs[k]
        ]
        result[stage] = dict(
            context=row["context"],
            positions=row["inputs"],
            inputs=inputs,
            labels=labels,
            missing_sources=missing,
            linked=sampler.linked,
            linked_shortfalls=sampler.shortfalls(),
        )
    return dict(complete=False, stages=result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--smoke", choices=["tiny", "pilot", "1b"])
    cli.add_argument("--capacity", action="store_true")
    cli.add_argument("--device", default="cpu")
    cli.add_argument("--data", type=Path, help="verify prepared real corpus and probe packing")
    cli.add_argument("--pack-all", action="store_true", help="replay every window and check quotas")
    cli.add_argument("--cap", type=int, choices=[65536, 131072, 524288, 1048576], default=1048576)
    cli.add_argument("--out", type=Path, help="write packing report as JSON")
    args = cli.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(4 if args.smoke == "1b" else 1)
    if args.data:
        corpus = Corpus(args.data, verify=True)
        if corpus.manifest["fixture"]:
            cli.error("schedule packing requires real data")
        result = packing_audit(corpus, args.cap, args.pack_all)
        if args.pack_all:
            args.out = args.out or args.data / f"packing-{args.cap}.json"
        if args.smoke:
            result["mixed_update"] = mixed_smoke(corpus, args.smoke, torch.device(args.device))
        report = json.dumps(result, indent=2)
        if args.out:
            args.out.parent.mkdir(exist_ok=True, parents=True)
            temp = args.out.with_suffix(".json.part")
            temp.write_text(report)
            temp.replace(args.out)
        else:
            print(report)
        raise SystemExit
    if args.pack_all or args.out:
        cli.error("--pack-all and --out require --data")
    print(counts("1b"))
    if args.smoke:
        smoke(args.smoke, torch.device(args.device))
    if args.capacity:
        capacity(torch.device(args.device))
