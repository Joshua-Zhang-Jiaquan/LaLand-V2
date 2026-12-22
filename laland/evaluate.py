"""Offline checkpoint evaluation. Gold evidence is used for scoring and explicit controls only."""

import argparse
import json
import math
import random
import time
from array import array
from collections import defaultdict
from copy import copy
from dataclasses import fields
from pathlib import Path
from statistics import mean

import torch
import torch.nn.functional as F

from .benchmarks import adapt, correct
from .checkpoints import check_identity, gate
from .data import MARK, Corpus, checksum
from .model import LaLand, Stream, cosine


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


def aligned_matches(data, tokens, limit=2):
    """Return up to limit matching uint16 offsets, ignoring unaligned byte matches."""
    needle = array("H", tokens).tobytes()
    start = 0
    hits = []
    while (i := data.find(needle, start)) != -1:
        if i % 2 == 0:
            hits.append(i // 2)
            if len(hits) == limit:
                break
        start = i + 1
    return hits


def trial_candidates(corpus, src, split, n, keys, trial, rng):
    """Draw distinct held-out documents and screen distractors for answer leakage."""
    count = corpus.manifest["profile"][src + "." + split]["records"]
    if count <= keys:
        raise ValueError("More held-out documents needed for retrieval")
    for attempt in range(64):
        start = trial + attempt
        docs = [corpus.get(src, split, (start + j) % count)["ids"][1:-1] for j in range(keys)]
        if min(map(len, docs)) < 16:
            continue
        facts = []
        for doc in docs:
            pos = rng.randint(0, len(doc) - 16)
            fact = doc[pos : pos + 16]
            facts.append(fact)
        spans = [f[j : j + 4] for j in (8, 12) for f in facts]
        if len({tuple(a) for a in spans}) != len(spans):
            continue
        filler = []
        for j in range(keys, min(count, keys + 2048)):
            doc = corpus.get(src, split, (start + j) % count)["ids"]
            buf = array("H", doc).tobytes()
            if not any(aligned_matches(buf, a) for a in spans):
                filler.extend(doc)
            if len(filler) >= n:
                break
        if not filler:
            continue
        yield facts, spans, (filler * math.ceil(n / len(filler)))[:n]
    raise ValueError(f"No unique matched retrieval examples in {src}.{split}")


def matched_trial(corpus, src, split, length, keys, trial, depth, rng):
    """Construct matched original, replacement and deletion trials from held-out text."""
    n = length - (10 * keys + 1)
    if n < 128 * keys:
        raise ValueError("Context too short for requested key count")
    offsets = [int((j + depth) * (n - 128) / keys) // 128 * 128 + 8 for j in range(keys)]
    if len(set(offsets)) != keys:
        raise ValueError("Increase context to avoid overlapping evidence")
    for facts, spans, body in trial_candidates(corpus, src, split, n, keys, trial, rng):
        query = []
        for fact in facts:
            query.extend([MARK["query"], *fact[:8], MARK["gap"]])
        query.append(MARK["answer"])
        background = body + query
        clean, changed = background.copy(), background.copy()
        for pos, fact in zip(offsets, facts):
            clean[pos - 8 : pos + 4] = fact[:12]
            changed[pos - 8 : pos + 4] = fact[:8] + fact[12:]
        # Screen the final inputs, including joins, query and altered evidence.
        for text, targets in [
            (background, [[]] * (2 * keys)),
            (clean, [[p] for p in offsets] + [[]] * keys),
            (changed, [[]] * keys + [[p] for p in offsets]),
        ]:
            buf = array("H", text).tobytes()
            if any(aligned_matches(buf, a) != goal for a, goal in zip(spans, targets)):
                break
        else:
            return (
                clean,
                changed,
                background,
                query,
                offsets,
                sum(spans[:keys], []),
                sum(spans[keys:], []),
            )


def order_trial(corpus, src, split, length, trial, depth, rng):
    """Two displayed versions of an opaque key and one unchanged, unrelated fact."""
    n = length - 10  # latest marker, eight key tokens and answer marker
    if n < 3 * 128:
        raise ValueError("Order controls require three separate evidence pages")
    offsets = [int((j + depth) * (n // 128) / 3) * 128 + 9 for j in range(3)]
    for facts, spans, body in trial_candidates(corpus, src, split, n, 2, trial, rng):
        key, unrelated = (f[:8] for f in facts)
        first, fixed, last = spans[:3]
        queries = [[MARK["latest"], *k, MARK["answer"]] for k in (key, unrelated)]
        for pos, k, v in zip(offsets, (key, unrelated, key), (first, fixed, last)):
            body[pos - 9 : pos + 5] = [MARK["passage"], *k, *v, MARK["eos"]]
        reverse = body.copy()
        a, b, c = offsets
        reverse[a : a + 4], reverse[c : c + 4] = last, first
        # Only value slots move. Reject ambiguous keys and cross-boundary answer leaks.
        valid = True
        for context, expected in ((body, (a, b, c)), (reverse, (c, b, a))):
            buf = array("H", context).tobytes()
            if aligned_matches(buf, unrelated) != [b - 8] or aligned_matches(buf, key, limit=3) != [
                a - 8,
                c - 8,
            ]:
                valid = False
                break
            for query in queries:
                data = buf + array("H", query).tobytes()
                if any(
                    aligned_matches(data, value) != [pos] for value, pos in zip(spans[:3], expected)
                ):
                    valid = False
                    break
        if valid:
            return (body, reverse), queries, (last, first), fixed, offsets


def score_order(predictions, latest, fixed):
    """Same wrong answers in both orders never earn the paired control point."""
    (forward, unrelated), (backward, other) = predictions
    update = (forward, backward) == latest
    control = unrelated == other == fixed
    return dict(
        forward_exact=int(forward == latest[0]),
        reverse_exact=int(backward == latest[1]),
        changed=int(forward != backward),
        both_latest_exact=int(update),
        unrelated_stable=int(unrelated == other),
        both_unrelated_exact=int(control),
        joint_exact=int(update and control),
    )


def order_controls(model, corpus, split, length, trials, steps, seed):
    rng = random.Random(seed)
    records = []
    for trial in range(trials):
        src = ("en_cc", "zh_cc")[(trial // 10 + trial) % 2]
        depth = (trial % 10 + 0.5) / 10
        contexts, queries, latest, fixed, offsets = order_trial(
            corpus, src, split, length, trial, depth, rng
        )
        predictions = []
        for body in contexts:
            base = model.prefill(ids(model, body))
            if not finite(base):
                raise FloatingPointError("Nonfinite order-control state")
            pair = []
            for j, query in enumerate(queries):
                branch = Stream(base.cache, base.last, copy(base.history))
                model.prefill(ids(model, query), branch)
                # Match the diffusion noise across the two display orders.
                torch.manual_seed(seed + 2 * trial + j)
                generated = model.generate(branch, 4, steps)
                if not finite(branch):
                    raise FloatingPointError("Nonfinite order-control prediction")
                pair.append(generated[0].tolist())
            predictions.append(pair)
        scores = score_order(predictions, latest, fixed)
        records.append(dict(source=src, depth=depth, offsets=offsets, **scores))

    def aggregate(items):
        return {
            k: mean(r[k] for r in items)
            for k in items[0]
            if k not in ("source", "depth", "offsets")
        }

    return dict(
        length=length,
        **aggregate(records),
        by_source={
            src: aggregate([r for r in records if r["source"] == src])
            for src in sorted({r["source"] for r in records})
        },
        trials=records,
    )


def retrieve(model, corpus, split, length, keys, trials, steps, seed):
    """Depth-stratified exact copying from held-out passages with matched ablations."""
    rng = random.Random(seed)
    records = []
    for trial in range(trials):
        src = ("en_cc", "zh_cc")[(trial // 10 + trial) % 2]
        depth = (trial % 10 + 0.5) / 10
        clean, changed, background, query, offsets, answer, alternate = matched_trial(
            corpus, src, split, length, keys, trial, depth, rng
        )
        s = model.prefill(ids(model, clean))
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
        donor = model.prefill(ids(model, background))
        altered = model.prefill(ids(model, changed))
        query_only = model.prefill(ids(model, query))
        row["finite"] &= finite(donor) and finite(altered) and finite(query_only)
        for mode in ("full", "removed", "altered", "query_only", "recent", "swapped", "oracle"):
            if mode == "oracle" and not valid:
                continue
            torch.manual_seed(seed + trial)
            base = {"removed": donor, "altered": altered, "query_only": query_only}.get(mode, s)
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
            row[mode] = int(generated[0].tolist() == (alternate if mode == "altered" else answer))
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
        altered_exact=mean(r["altered"] for r in records),
        query_only_exact=mean(r["query_only"] for r in records),
        by_source={
            src: {
                mode: mean(r[mode] for r in records if r["source"] == src)
                for mode in ("full", "removed", "altered", "query_only", "recent", "swapped")
            }
            for src in sorted({r["source"] for r in records})
        },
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
    if min(args.keys, args.limit, args.trials) < 1:
        raise ValueError("keys, limit and trials must be positive")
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
            report["order_controls"] = order_controls(
                m, corpus, args.split, args.length, args.trials, args.steps, args.seed
            )
        if args.million_dry_run:
            s = m.prefill(ids(m, (prompt * (1048576 // len(prompt) + 1))[:1048576]))
            report["million_dry_run"] = (
                finite(s) and s.history.total_pages == 8188 and s.history.recent.size(1) == 32
            )
        if args.reference:
            report["identity"] = check_identity(args.checkpoint)
            report["reference"] = check_identity(args.reference)
            report["protocol"] = dict(
                version=1,
                **{
                    k: getattr(args, k)
                    for k in ("steps", "seed", "limit", "trials", "keys", "length", "split")
                },
            )
            ref, ref_step = restore(args.reference, args.device, manifest)
            if ref.variant != m.variant or ref.config["size"] != m.config["size"]:
                raise ValueError("Use a matching stage B checkpoint")
            report.update(
                reference_nll=validation(ref, corpus, args.split, args.limit),
                reference_step=ref_step,
            )
            report["gate_passed"] = gate(report, report["identity"], args.length)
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
