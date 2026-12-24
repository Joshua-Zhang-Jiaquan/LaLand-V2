"""Held-out H/L losses, cached incremental scoring and controlled retrieval."""

import argparse
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from .hl_checkpoint import model_at, publish
from .hl_config import digest, seed
from .hl_data import Corpus, check_validation, domain, validation_windows
from .hl_objective import collate, stream_ce


def prediction(pair, h):
    # Padded vocabulary rows deliberately have -inf logits and cannot be chosen.
    scores = pair.low.logits(h)[..., : pair.low.text_vocab]
    if not bool(torch.isfinite(scores).all()):
        raise ValueError("Nonfinite eligible text logits")
    return int(scores.argmax(-1).item())


def dev(pair, corpus, split, limit, draws, controls=()):
    device = pair.low.embed.weight.device
    output = []
    words = Counter()
    losses = Counter()
    byte_totals = Counter()
    changed = Counter()
    queries = 0
    for i in validation_windows(corpus, split, limit):
        for piece in corpus.window(i, split):
            ids, valid = collate([piece], device)
            count = int(valid.sum())
            if count == 0:
                continue
            label = domain(piece["source"])
            sample = digest([piece["document"], piece["offset"]])
            item = dict(
                id=sample,
                domain=label,
                tokens=count,
                mask=digest(piece["active"].tolist()),
                losses=defaultdict(list),
            )
            raw = piece["ids"]
            if corpus.tokenizer:
                mask = piece["active"]
                spans = np.where(np.diff(np.r_[False, mask, False]))[0].reshape(-1, 2)
                item["bytes"] = sum(
                    len(
                        corpus.tokenizer.decode(
                            raw[a:b].tolist(), skip_special_tokens=False
                        ).encode()
                    )
                    for a, b in spans
                )
                byte_totals[label] += item["bytes"]
            for draw in range(draws):
                state = pair.initial(1, [piece["document"]], [piece["offset"]], seed("eval"), draw)
                for mode in ("full", *controls):
                    scores, last = stream_ce(pair, ids, valid, state, control=mode)
                    if controls:
                        response = prediction(pair, last)
                        if mode == "full":
                            base = response
                            queries += 1
                        else:
                            changed[mode] += int(response != base)
                    loss = scores[0].item()
                    if not math.isfinite(loss):
                        raise ValueError("Nonfinite evaluation loss")
                    item["losses"][mode].append(loss)
            item["nll"] = float(np.mean(item["losses"]["full"])) / count
            losses[label] += count * item["nll"]
            words[label] += count
            output.append(item)
    if not output:
        raise ValueError("Empty held-out split")
    domains = {k: losses[k] / n for k, n in words.items()}
    check_validation(domains)
    return dict(
        split=split,
        domains=domains,
        mean=float(np.mean(list(domains.values()))),
        items=output,
        changed_fraction={k: v / queries for k, v in changed.items()},
        bits_per_byte={k: losses[k] / math.log(2) / v for k, v in byte_totals.items() if v},
    )


def incremental(pair, ids, identity, limit=1, chunk=256, control=None):
    device = pair.low.embed.weight.device
    s = pair.initial(1, [identity], seed=seed("eval"))
    for i in range(0, len(ids), chunk):
        x = torch.tensor(ids[i : i + chunk], dtype=torch.long, device=device)[None]
        h, s, _, _ = pair.hidden(x, s, control=control)
    selected = s.selected
    predictions = []
    for i in range(limit):
        next_id = prediction(pair, h[:, -1])
        predictions.append(next_id)
        if i + 1 < limit:
            h, s, _, _ = pair.hidden(torch.tensor([[next_id]], device=device), s, control=control)
    if not finite(s):
        raise ValueError("Nonfinite archive state")
    return predictions, selected, s


def finite(s):
    tensors = [s.keys, s.values, s.pending, s.guide] + [
        t for layer in (*s.early, *s.high, *s.late) for t in layer
    ]
    return all(t is None or bool(torch.isfinite(t).all()) for t in tensors)


def heldout(corpus, split, src, n):
    buf = []
    for idx in range(corpus.windows(split)):
        for p in corpus.window(idx, split):
            if p["source"] == src:
                buf.extend(p["ids"].tolist())
            if len(buf) >= n:
                return buf[:n]
    raise ValueError(f"Insufficient {src} held-out positions for {n}")


def retrieval(pair, corpus, split, length, trials):
    k = pair.config["stride"]
    page = k * pair.config["page"]
    if length < page * 4 or length % k or page < k + 19:
        raise ValueError("Unaligned retrieval length")
    # The anchor consuming the last query token predicts the first answer.
    # Keep the nominal length as a cap and the key immediately before the answer.
    anchor = length - k
    rows = []
    for src in ["en_cc", "zh_cc"]:
        raw = heldout(corpus, split, src, length + trials * 1024)
        distractors = np.asarray(raw[:length], dtype="<u4").tobytes()
        for j in range(trials):
            base = raw[: anchor + 1]
            start = length + j * 1024
            for off in range(start, start + 1024 - 28, 4):
                tail = raw[off : off + 28]
                key, answer, other, fixed, key2 = (
                    tail[:8],
                    tail[8:12],
                    tail[12:16],
                    tail[16:20],
                    tail[20:28],
                )
                probes = (key, answer, other, fixed, key2)
                if len(set(map(tuple, probes))) != len(probes):
                    continue
                if any(np.asarray(pat, dtype="<u4").tobytes() in distractors for pat in probes):
                    continue
                if any(
                    np.asarray(pat, dtype="<u4").tobytes()
                    in np.asarray(key + key2, dtype="<u4").tobytes()
                    for pat in (answer, other, fixed)
                ):
                    continue
                break
            else:
                raise ValueError("Insufficient unambiguous held-out evidence")
            pos = page * int(((j % 10) + 0.5) / 10 * (length // page - 2))
            idx = pos // page
            base[-8:] = key
            full = base.copy()
            full[pos : pos + 12] = key + answer
            identity = (src, j)
            pred, ids, s = incremental(pair, full, identity, 4)
            removed, _, _ = incremental(pair, base, identity, 4)
            ranked = [p for p in ids[0, -1].tolist() if p >= 0] if ids is not None else []
            # Two orders, fixed unrelated evidence, identical query and stochastic stream.
            changed = unchanged = True
            for old, new in ((answer, other), (other, answer)):
                prompt = base.copy()
                prompt[pos : pos + 12] = key + old
                prompt[length - page * 2 : length - page * 2 + 12] = key2 + fixed
                prompt[length - page : length - page + 12] = key + new
                changed &= incremental(pair, prompt, identity, 4)[0] == new
                prompt[-8:] = key2
                unchanged &= incremental(pair, prompt, identity, 4)[0] == fixed
            rows.append(
                dict(
                    lang=src,
                    trial=j,
                    depth=j % 10,
                    query_end=anchor,
                    read_anchor=(s.anchors - 1) * k,
                    stride=k,
                    hit=idx in ranked,
                    hit4=idx in ranked[:4],
                    hit8=idx in ranked[:8] if pair.config["topk"] >= 8 else None,
                    exact=pred == answer,
                    removed=removed == answer,
                    latest=changed,
                    unrelated=unchanged,
                    prediction=pred,
                    removed_prediction=removed,
                    ranked=ranked,
                    target=answer,
                )
            )
    return rows


def check_trial(r, length, stride, topk, vocab):
    if (
        not isinstance(r, dict)
        or r.get("lang") not in ("en_cc", "zh_cc")
        or type(r.get("trial")) is not int
        or not 0 <= r["trial"] < 20
        or type(r.get("depth")) is not int
        or r["depth"] != r["trial"] % 10
    ):
        raise ValueError("Invalid retrieval trial")
    if (
        any(type(r.get(k)) is not int for k in ("stride", "query_end", "read_anchor"))
        or r["stride"] != stride
        or r["query_end"] != length - stride
        or r["read_anchor"] != r["query_end"]
    ):
        raise ValueError("Require retrieval after the complete query at the deployed stride")
    flags = ("hit", "hit4", "exact", "removed", "latest", "unrelated")
    if any(type(r.get(k)) is not bool for k in flags):
        raise ValueError("Require boolean retrieval outcomes")
    for name in ("target", "prediction", "removed_prediction"):
        tokens = r.get(name)
        if (
            not isinstance(tokens, list)
            or len(tokens) != 4
            or any(type(t) is not int or not 0 <= t < vocab for t in tokens)
        ):
            raise ValueError("Invalid retrieval tokens")
    pages = length // (16 * stride)
    idx = int((r["depth"] + 0.5) / 10 * (pages - 2))
    ranked = r.get("ranked")
    if (
        not isinstance(ranked, list)
        or len(ranked) > topk
        or any(type(p) is not int or not 0 <= p < pages - 1 for p in ranked)
        or len(set(ranked)) != len(ranked)
    ):
        raise ValueError("Invalid retrieved pages")
    if (
        r["hit"] is not (idx in ranked)
        or r["hit4"] is not (idx in ranked[:4])
        or r.get("hit8") is not ((idx in ranked[:8]) if topk >= 8 else None)
        or r["exact"] is not (r["prediction"] == r["target"])
        or r["removed"] is not (r["removed_prediction"] == r["target"])
    ):
        raise ValueError("Retrieval outcomes disagree with raw evidence")


def promotion(rows, dev_now, reference, length, capacity, stride=8, topk=4, vocab=248320):
    required = {"english", "chinese"}
    if not required <= dev_now.keys() or not required <= reference.keys():
        raise ValueError("Need both languages")
    if type(length) is not int or length not in (131072, 524288):
        raise ValueError("Invalid promotion length")
    if type(capacity) is not bool:
        raise ValueError("Require a boolean capacity result")
    if length == 524288 and not capacity:
        return False
    if (
        type(stride) is not int
        or stride not in (4, 8, 16)
        or not isinstance(rows, list)
        or len(rows) != 40
    ):
        raise ValueError("Require 20 retrieval trials per language at the deployed stride")
    for r in rows:
        check_trial(r, length, stride, topk, vocab)
    if len({(r["lang"], r["trial"]) for r in rows}) != 40:
        raise ValueError("Repeated retrieval trial")
    for field, lang in [("english", "en_cc"), ("chinese", "zh_cc")]:
        group = [r for r in rows if r["lang"] == lang]
        if len(group) != 20 or Counter(r["depth"] for r in group) != Counter(
            {i: 2 for i in range(10)}
        ):
            return False
        if any(type(m[field]) not in (float, int) for m in (dev_now, reference)):
            raise ValueError("Invalid language NLL")
        if not (0 < dev_now[field] <= 1.02 * reference[field] < math.inf):
            return False
        if (
            sum(r["hit"] for r in group) < 14
            or sum(int(r["exact"]) - int(r["removed"]) for r in group) < 2
        ):
            return False
    return True


@torch.inference_mode()
def evaluate(a):
    model, m = model_at(a.checkpoint, a.device)
    corpus = Corpus(a.data)
    if (
        m["run"]["tokenizer"] != digest(corpus.manifest.get("tokenizer"))
        or corpus.manifest["vocab"] != model.config["vocab"]
        or corpus.text_vocab != model.low.text_vocab
    ):
        raise ValueError("Different vocabulary")
    if a.out.exists():
        raise FileExistsError(a.out)
    if min(a.draws, a.limit, a.trials) < 1:
        raise ValueError("Invalid sample count")
    report = dict(
        checkpoint=digest(m),
        data=corpus.digest,
        model=m["run"]["variant"],
        config=model.config,
        size=model.config["size"],
        seed=m["run"]["seed"],
        tokenizer=m["run"]["tokenizer"],
        phase=m["run"].get("phase"),
        horizon=m["run"].get("horizon"),
        branch=m["run"].get("branch"),
        foundation=m["run"].get("foundation"),
        velocity=m["run"].get("velocity"),
        source=m["source"],
        precision="bf16" if a.device.startswith("cuda") else "fp32",
        suite=a.suite,
        draws=a.draws,
        history=model.history,
        fixture=corpus.report["fixture"],
        step=m["step"],
    )
    if a.suite in ("panel", "cost") and corpus.digest != m["run"]["data"]:
        raise ValueError("Unmatched evaluation inputs")
    with torch.autocast(
        torch.device(a.device).type, dtype=torch.bfloat16, enabled=a.device.startswith("cuda")
    ):
        if a.suite in ("development", "confirmation", "test", "gate"):
            split = "dev" if a.suite in ("development", "gate") else a.suite
            if a.suite != "gate" and corpus.digest != m["run"]["data"]:
                raise ValueError("Different corpus")
            controls = ("zero_gate", "shuffle", "no_history") if a.controls else ()
            report.update(dev(model, corpus, split, a.limit, a.draws, controls))
            if a.length:
                model.high.archive.capacity = max(
                    model.high.archive.capacity,
                    math.ceil(a.length / (model.config["stride"] * model.config["page"])),
                )
                report["archive_pages"] = model.high.archive.capacity
                report["length"] = a.length
                report["retrieval"] = retrieval(model, corpus, split, a.length, a.trials)
            if a.suite == "gate":
                if (
                    a.length not in (131072, 524288)
                    or a.trials != 20
                    or corpus.width != 4096
                    or a.limit != 100
                    or a.draws != 1
                ):
                    raise ValueError(
                        "Use default reference evaluation, 20 trials per language and 4K store"
                    )
                reference, rm = model_at(a.reference, a.device)
                if rm["run"]["data"] != corpus.digest or any(
                    rm["run"][k] != m["run"][k] for k in ("variant", "seed", "history")
                ):
                    raise ValueError("Wrong frozen reference")
                baseline = dev(reference, corpus, split, a.limit, 1)
                capacity = False
                if a.length == 524288:
                    model.high.archive.capacity = 1048576 // (16 * model.config["stride"])
                    _, _, state = incremental(
                        model, heldout(corpus, split, "en_cc", 1048576), "capacity"
                    )
                    capacity = finite(state) and state.position == 1048576
                report.update(capacity=capacity, reference=digest(rm), baseline=baseline["domains"])
                report["passed"] = promotion(
                    report["retrieval"],
                    report["domains"],
                    report["baseline"],
                    a.length,
                    capacity,
                    model.config["stride"],
                    model.config["topk"],
                    model.low.text_vocab,
                )
        else:
            from .hl_panel import checkpoint_track, panel, performance

            if not corpus.tokenizer:
                raise ValueError("Need an actual tokenizer")
            checkpoint_track(m, a.track)
            report.update(track=a.track, checkpoint_meta=m)
            if a.suite == "panel":
                report.update(panel(model, corpus.tokenizer, a.cases, a.track, a.batch))
            else:
                report.update(performance(model, corpus, a.batch, a.requests, a.repeats))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    publish(a.out, report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "data", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument(
        "--suite",
        choices=["development", "confirmation", "test", "gate", "panel", "cost"],
        default="development",
    )
    p.add_argument("--track", choices=["base", "post"], default="base")
    p.add_argument("--reference", type=Path)
    p.add_argument("--cases", type=Path)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--limit", type=int, default=100)
    p.add_argument("--trials", type=int, default=20)
    p.add_argument("--length", type=int)
    p.add_argument("--batch", type=int, choices=[1, 8], default=1)
    p.add_argument("--requests", type=int, default=100)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--draws", type=int, default=1)
    p.add_argument("--controls", action="store_true")
    evaluate(p.parse_args())


if __name__ == "__main__":
    main()
