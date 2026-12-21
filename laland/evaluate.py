"""Offline checkpoint evaluation. Gold evidence is used for scoring and explicit controls only."""

import argparse
import json
import math
import random
import time
from collections import defaultdict
from copy import copy
from dataclasses import fields
from pathlib import Path
from statistics import mean

import torch
import torch.nn.functional as F

from .benchmarks import adapt, correct
from .data import MARK, Corpus, checksum
from .model import LaLand, Stream, cosine


def gate(report, length, step, manifest, variant):
    try:
        baseline = report["reference_nll"]
        long = report["retrieval"]
        return (
            report["step"] == step
            and report["manifest"] == manifest
            and report["variant"] == variant
            and report["reference_step"] == 42000
            and report["split"] == "val"
            and long["length"] == length
            and long["keys"] == 1
            and long["eligible"] >= 10
            and long["finite"]
            and long["page_recall"] >= 0.70
            and long["exact"] - long["removed_exact"] >= 0.10 - 1e-8
            and all(
                0 < report["nll"][k] <= 1.02 * baseline[k] < math.inf for k in ("en_cc", "zh_cc")
            )
            and (length < 524288 or report["million_dry_run"])
        )
    except (KeyError, TypeError):
        return False


def restore(path, device, manifest):
    payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if payload["manifest"] != manifest:
        raise ValueError("Evaluation corpus differs from checkpoint")
    m = LaLand(payload["config"], payload["variant"])
    m.load_state_dict(payload["model"])
    if payload["step"] <= payload["config"]["training"]["schedule"][0]["last_update"]:
        m.variant = "baseline"
    return m.to(device).eval(), payload["step"]


def ids(model, tokens):
    return torch.tensor([tokens], device=model.backbone.embed.weight.device, dtype=torch.long)


def finite(s):
    tensors = [s.last, *[x for pair in s.cache for x in pair]]
    tensors.extend(x for f in fields(s.history) if torch.is_tensor(x := getattr(s.history, f.name)))
    return bool(torch.stack([torch.isfinite(x).all() for x in tensors]).all())


def validation(model, corpus, split, limit):
    result = {}
    for src in ("en_cc", "zh_cc"):
        total = count = 0
        for i in range(limit):
            doc = corpus.get(src, split, i)
            if doc is None:
                break
            x = ids(model, doc["ids"][:4096])
            y = x.masked_fill(~torch.tensor([doc["mask"][:4096]], device=x.device), -100)
            s = Stream()
            for j in range(0, x.size(1) - 1, 256):
                h = model.commit(x[:, j : min(j + 256, x.size(1) - 1)], s, history=False)[0]
                target = y[:, j + 1 : j + 257].flatten()
                total += F.cross_entropy(
                    model.logits(h)[0], target, reduction="sum", ignore_index=-100
                ).item()
                count += int((target != -100).sum())
        if count:
            result[src] = total / count
    return result


def diagnostics(model, corpus, split, steps, path):
    """Decoder counterfactuals on a held-out paired continuation. Separate from sampling."""
    if model.variant in ("baseline", "sparse", "iterative"):
        return {}
    docs = [corpus.get(src, split, 0) for src in ("en_cc", "zh_cc")]
    if not all(d and len(d["ids"]) >= 32 for d in docs):
        return {}
    x = torch.tensor([d["ids"][:32] for d in docs], device=model.probes.P.device)
    s = model.prefill(x[:, :16])
    cond = model.condition(s)
    # Map just the frozen label weights. Keep the sampled path teacher-free.
    from .train import frozen_teacher

    teacher = frozen_teacher(model)
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)["teacher"]
    teacher.load_state_dict(state)
    future = teacher(x, teacher=True)[3][:, 16:]
    z = model.target(cond, future)
    target = F.linear(future.float(), model.probes.P)
    reconstruction = (z * model.probes.scale) @ cond.basis.mT
    result = {
        "projection_mse": float((target - reconstruction).square().mean()),
        "plan_variance": float(z.var()),
    }
    t = torch.full((2,), 0.5, device=x.device)
    a, b = cosine(t)
    noisy = a * z + b * torch.randn_like(z)
    paired = a * noisy - b * model.denoiser(noisy, t, model.denoiser.context(cond))
    plans = {
        "projected": z,
        "paired": paired,
        "missing": torch.zeros_like(z),
        "swapped": z.flip(0),
        "sampled": None,
    }
    for name, plan in plans.items():
        h = model.sample(cond, steps) if plan is None else model.decode(cond, plan)
        logits = model.logits(h)
        result[name] = {
            "ce": float(F.cross_entropy(logits.flatten(0, 1), x[:, 16:].flatten())),
            "slot_accuracy": (logits.argmax(-1) == x[:, 16:]).float().mean(0).tolist(),
        }
    return result


def retrieve(model, corpus, split, length, keys, trials, steps, seed):
    """Depth-stratified exact copying from held-out passages with matched ablations."""
    rng = random.Random(seed)
    records = []
    for trial in range(trials):
        src = ("en_cc", "zh_cc")[(trial // 10 + trial) % 2]
        count = corpus.manifest["profile"][src + "." + split]["records"]
        docs = [corpus.get(src, split, (trial + j) % count)["ids"][1:-1] for j in range(keys)]
        if count <= keys or min(map(len, docs)) < 12:
            raise ValueError("More held-out documents needed for retrieval")
        query = []
        answer = []
        facts = []
        for doc in docs:
            start = rng.randint(0, len(doc) - 12)
            fact = doc[start : start + 12]
            facts.append(fact)
            query.extend([MARK["query"], *fact[:8], MARK["gap"]])
            answer.extend(fact[8:])
        query.append(MARK["answer"])
        n = length - len(query)
        if n < 128 * keys:
            raise ValueError("Context too short for requested key count")
        # Fill with held-out distractors. Suppress accidental repeats of targets.
        filler = []
        for i in range(keys, min(count, keys + 2048)):
            doc = corpus.get(src, split, (trial + i) % count)["ids"]
            if not any(
                any(doc[j : j + 4] == fact[8:] for j in range(len(doc) - 3)) for fact in facts
            ):
                filler.extend(doc)
            if len(filler) >= n:
                break
        if not filler:
            raise ValueError("No uncontaminated distractors")
        background = (filler * math.ceil(n / len(filler)))[:n]
        clean = background.copy()
        offsets = []
        depth = (trial % 10 + 0.5) / 10
        for j, fact in enumerate(facts):
            pos = int((j + depth) * (n - 128) / keys)
            pos = pos // 128 * 128
            clean[pos : pos + 12] = fact
            offsets.append(pos + 8)
        if len(set(offsets)) != keys:
            raise ValueError("Increase context to avoid overlapping evidence")
        s = model.prefill(ids(model, clean + query))
        pages = [s.history.page_index(pos) for pos in offsets]
        valid = all(p is not None for p in pages)
        chosen = model.condition(s).selected[0].tolist() if valid else []
        row = dict(
            source=src,
            depth=depth,
            finite=finite(s),
            eligible=valid,
            hits=sum(p in chosen for p in pages),
            supports=keys,
        )
        donor = model.prefill(ids(model, background + query))
        row["finite"] &= finite(donor)
        for mode in ("full", "removed", "recent", "swapped", "oracle"):
            if mode == "oracle" and not valid:
                continue
            torch.manual_seed(seed + trial)
            base = donor if mode == "removed" else s
            # commit replaces tensor fields, so a shallow history copy isolates the branch.
            branch = Stream(base.cache, base.last, copy(base.history))
            if mode == "swapped":
                branch.history.keys, branch.history.codes = donor.history.keys, donor.history.codes
            generated = model.generate(
                branch,
                len(answer),
                steps,
                mode="recent" if mode == "recent" else "full",
                oracle=pages if mode == "oracle" else None,
            )
            row[mode] = int(generated[0].tolist() == answer)
        records.append(row)
    eligible = [r for r in records if r["eligible"]]
    hits = [r for r in eligible if r["hits"] == keys]
    return dict(
        length=length,
        keys=keys,
        eligible=len(eligible),
        finite=all(r["finite"] for r in records),
        page_recall=sum(r["hits"] for r in eligible) / max(1, len(eligible) * keys),
        all_support=len(hits) / max(1, len(eligible)),
        conditional_exact=mean(r["full"] for r in hits) if hits else None,
        exact=mean(r["full"] for r in records),
        removed_exact=mean(r["removed"] for r in records),
        trials=records,
    )


def benchmark(model, tok, path, steps):
    """Score local benchmark exports. Choices use length-normalized block log scores."""
    groups = defaultdict(list)
    for line in path.read_text().splitlines():
        item = adapt(json.loads(line))
        prefix = [MARK["doc"], *tok.encode(item["prompt"]).ids]
        if "choices" in item:
            scores = []
            prompt = model.prefill(ids(model, prefix))
            h = (
                prompt.last[:, None]
                if model.variant == "baseline"
                else model.sample(model.condition(prompt), steps)
            )
            first = model.logits(h).log_softmax(-1)
            for choice in item["choices"]:
                tokens = tok.encode(choice).ids
                if not tokens:
                    raise ValueError("empty choice")
                s = Stream(prompt.cache, prompt.last, copy(prompt.history))
                logits = first
                score = 0
                for i in range(0, len(tokens), first.size(1)):
                    part = ids(model, tokens[i : i + first.size(1)])
                    if i:
                        h = (
                            s.last[:, None]
                            if model.variant == "baseline"
                            else model.sample(model.condition(s), steps)
                        )
                        logits = model.logits(h).log_softmax(-1)
                    score += float(logits[:, : part.size(1)].gather(2, part.unsqueeze(-1)).sum())
                    if i + first.size(1) < len(tokens):
                        model.commit(part, s)
                scores.append(score / len(tokens))
            ok = scores.index(max(scores)) == item["answer"]
        else:
            prediction = model.generate(
                model.prefill(ids(model, prefix)),
                item.get("max_tokens", 128),
                steps,
                eos=MARK["eos"],
            )
            text = tok.decode(prediction[0].tolist()).strip()
            ok = correct(text, item)
        groups[item["suite"]].append(int(ok))
    return {name: dict(accuracy=mean(vals), count=len(vals)) for name, vals in groups.items()}


def performance(model, prompt, batch, steps, length=64):
    x = ids(model, prompt).expand(batch, -1)

    def now():
        if x.is_cuda:
            torch.cuda.synchronize()
        return time.perf_counter()

    if x.is_cuda:
        torch.cuda.reset_peak_memory_stats()
    times = []

    def mark(_):
        if not times:
            times.append(now())

    start = now()
    s = model.prefill(x)
    end_prefill = now()
    output = model.generate(s, length, steps, on_block=mark)
    end = now()
    tensors = [s.last, *[z for pair in s.cache for z in pair]]
    tensors.extend(x for x in vars(s.history).values() if torch.is_tensor(x))
    seqs = output.tolist()

    def diversity(n):
        return mean(len(set(zip(*(seq[i:] for i in range(n))))) / (length - n + 1) for seq in seqs)

    return dict(
        batch=batch,
        steps=steps,
        ttft_ms=1000 * (times[0] - start),
        tokens_per_second=batch * length / (end - end_prefill),
        end_to_end_tps=batch * length / (end - start),
        state_bytes_per_stream=sum(t.numel() * t.element_size() for t in tensors) // batch,
        peak_cuda_bytes=torch.cuda.max_memory_allocated() if x.is_cuda else None,
        distinct_2=diversity(2),
        repeated_4gram_fraction=1 - diversity(4),
        block_repeats=mean(
            seq[j : j + 16] == seq[j - 16 : j] for seq in seqs for j in range(16, length, 16)
        ),
    )


@torch.inference_mode()
def evaluate(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    corpus = Corpus(args.data)
    manifest = checksum(args.data / "manifest.json")
    m, step = restore(args.checkpoint, args.device, manifest)
    report = dict(
        step=step,
        manifest=manifest,
        variant=m.variant,
        split=args.split,
        seed=args.seed,
        steps=args.steps,
        fixture=corpus.manifest["fixture"],
        device=args.device,
    )
    with torch.autocast(
        torch.device(args.device).type, dtype=torch.bfloat16, enabled=args.device.startswith("cuda")
    ):
        report["nll"] = validation(m, corpus, args.split, args.limit)
        report["diagnostics"] = diagnostics(m, corpus, args.split, args.steps, args.checkpoint)
        if args.cases:
            report["benchmarks"] = benchmark(m, corpus.tok, args.cases, args.steps)
        prompt = corpus.get("en_cc", args.split, 0)["ids"][:128]
        report["performance"] = [performance(m, prompt, b, args.steps) for b in args.batch]
        if args.length:
            report["retrieval"] = retrieve(
                m, corpus, args.split, args.length, args.keys, args.trials, args.steps, args.seed
            )
        if args.million_dry_run:
            s = m.prefill(ids(m, (prompt * (1048576 // len(prompt) + 1))[:1048576]))
            report["million_dry_run"] = (
                finite(s) and s.history.total_pages == 8188 and s.history.recent.size(1) == 32
            )
        if args.reference:
            ref, ref_step = restore(args.reference, args.device, manifest)
            if ref.variant != m.variant or ref.config["size"] != m.config["size"]:
                raise ValueError("Use a matching stage B checkpoint")
            report.update(
                reference_nll=validation(ref, corpus, args.split, args.limit),
                reference_step=ref_step,
            )
            report["gate_passed"] = gate(report, args.length, step, manifest, m.variant)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False))
    print(args.out, report["nll"], "gate", report.get("gate_passed", "not requested"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "checkpoint", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--reference", type=Path)
    p.add_argument("--cases", type=Path)
    p.add_argument("--steps", type=int, choices=[1, 2, 4, 8], default=4)
    p.add_argument("--length", type=int)
    p.add_argument("--keys", type=int, default=1)
    p.add_argument("--trials", type=int, default=20)
    p.add_argument("--limit", type=int, default=100)
    p.add_argument("--seed", type=int, default=20261221)
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--batch", type=int, nargs="+", default=[1, 8])
    p.add_argument("--million-dry-run", action="store_true")
    evaluate(p.parse_args())


if __name__ == "__main__":
    main()
