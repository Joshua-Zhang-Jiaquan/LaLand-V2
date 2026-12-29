"""Frozen benchmark adapter. Export, prediction and scoring are separate trust boundaries.

The caller supplies a pre-authorized stream after protocol lock. No dataset fetching,
suite imports, arbitrary command execution or generated program execution occurs here.
"""

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import json
import math
import re
import time
from urllib.parse import urlparse

import torch

from data import TOKENIZER, check
from . import inference
from .long_context import digest, is_hash

SUITES = (
    "ruler",
    "longbench",
    "longbench_v2",
    "babilong",
    "nolima",
    "hellaswag",
    "arc_easy",
    "arc_challenge",
    "piqa",
    "winogrande",
    "mmlu",
    "mmlu_pro",
    "ceval",
    "cmmlu",
    "gsm8k",
    "math_500",
    "cmath",
    "boolq",
    "openbookqa",
    "humaneval_plus",
)


def _json(raw):
    def unique(items):
        result = dict(items)
        check(len(result) == len(items), "duplicate JSON key")
        return result

    def invalid(value):
        raise ValueError("invalid JSON constant")

    return json.loads(raw, object_pairs_hook=unique, parse_constant=invalid)


def _artifact(raw, expected):
    check(
        is_hash(expected) and hashlib.sha256(raw).hexdigest() == expected,
        "artifact digest mismatch",
    )


def _revision(source):
    url = urlparse(source.get("repo") or "")
    check(
        url.scheme == "https"
        and url.hostname
        and url.path
        and not url.username
        and not url.password
        and not url.query
        and not url.fragment
        and not url.path.endswith(".git")
        and re.fullmatch("[0-9a-f]{40}|[0-9a-f]{64}", source.get("revision") or ""),
        "unpinned benchmark revision",
    )


def export_pin(registry, expected, suite, export_sha256):
    """Resolve one immutable export, including any inherited suite-level fields."""
    _artifact(registry, expected)
    check(suite in SUITES and is_hash(export_sha256), "unregistered benchmark")
    catalog = _json(registry)
    check(catalog.get("state", "locked") == "locked", "benchmark registry is not locked")
    matches = []
    for group in catalog["suites"]:
        if group["id"] != suite:
            continue
        defaults = {k: v for k, v in group.items() if k != "exports"}
        for export in group.get("exports", [{}]):
            check("id" not in export or export["id"] == suite, "changed suite identity")
            resolved = {**defaults, **export}
            if resolved.get("export_sha256") == export_sha256:
                matches.append(resolved)
    check(len(matches) == 1, "missing or ambiguous benchmark export")
    pin = matches[0]
    for key in ("dataset", "scorer"):
        _revision(pin[key])
    check(
        isinstance(pin["scorer"].get("entrypoint"), str)
        and pin["scorer"]["entrypoint"].strip()
        and all(is_hash(pin.get(k)) for k in ("template_sha256", "scorer_sha256"))
        and type(pin.get("count")) is int
        and pin["count"] > 0
        and pin.get("expected_rows", pin["count"]) == pin["count"]
        and isinstance(pin.get("split"), str)
        and pin["split"].strip(),
        "incomplete benchmark lock",
    )
    check(
        pin["mode"] in ("choice", "generate", "isolated_code")
        and (suite == "humaneval_plus") == (pin["mode"] == "isolated_code"),
        "unsafe benchmark mode",
    )
    check(suite != "math_500" or pin["count"] == 500, "MATH-500 requires the exact 500-case export")
    if pin["mode"] == "choice":
        check(pin.get("normalization") in ("sum", "mean"), "missing choice normalization")
    else:
        check(type(pin.get("limit")) is int and pin["limit"] > 0, "missing output limit")
    if suite in ("mmlu_pro", "ceval"):
        check(
            pin["mode"] == "choice" and pin.get("limit") in (0, 1),
            "locked single-token labels required",
        )
    return pin


@dataclass(frozen=True)
class Request:
    key: str
    prompt: str
    choices: tuple


def requests(stream, pin):
    """Authenticate the complete export before parsing, and hide all grading fields."""
    check(stream.seekable(), "need a pinned seekable export")
    stream.seek(0)
    h = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1048576), b""):
        check(isinstance(chunk, bytes), "binary export required")
        h.update(chunk)
    check(h.hexdigest() == pin["export_sha256"], "changed export")
    stream.seek(0)
    h = hashlib.sha256()
    keys = set()
    for line in stream:
        h.update(line)
        row = _json(line)
        check(
            type(row["id"]) in (str, int)
            and bool(str(row["id"]).strip())
            and row["suite"] == pin["id"]
            and isinstance(row["prompt"], str)
            and row["prompt"],
            "invalid request",
        )
        key = str(row["id"])
        check(key not in keys, "duplicate request")
        keys.add(key)
        options = row.get("choices", [])
        check(
            type(options) is list
            and all(isinstance(o, str) and o for o in options)
            and len(set(options)) == len(options)
            and (len(options) >= 2 if pin["mode"] == "choice" else len(options) == 0),
            "invalid choices",
        )
        yield Request(key, row["prompt"], tuple(options))
    check(
        h.hexdigest() == pin["export_sha256"] and len(keys) == pin["count"],
        "changed export or inventory",
    )


def _encode(case, tok, pin):
    def encode(text):
        return tok.encode(text, add_special_tokens=False).ids

    ids = encode(case.prompt)
    check(ids, "empty tokenized prompt")
    options = []
    for text in case.choices:
        full = encode(case.prompt + text)
        check(full[: len(ids)] == ids and len(full) > len(ids), "unstable choice boundary")
        options.append(full[len(ids) :])
    check(len({tuple(v) for v in options}) == len(options), "indistinguishable choices")
    if pin["id"] in ("mmlu_pro", "ceval"):
        check(all(len(o) == 1 for o in options), "multi-token label")
    # No answer, scorer or export digest enters the per-request seed.
    seed = int(digest([pin["id"], case.key, case.prompt, case.choices])[:8], 16)
    return dict(
        id=case.key,
        prompt=ids,
        options=options,
        labels=case.choices,
        seed=seed,
        request=digest([pin["id"], case.key, case.prompt, case.choices]),
    )


def _batches(stream, pin, tok, batch, max_pending_tokens=2**21):
    """Bound delayed requests and bucket by actual token length with no padding."""
    buckets = OrderedDict()
    pending = 0
    for case in requests(stream, pin):
        item = _encode(case, tok, pin)
        key = (len(item["prompt"]), tuple(map(len, item["options"])))
        n = key[0] + sum(key[1])
        buckets.setdefault(key, []).append(item)
        pending += n
        if len(buckets[key]) == batch:
            pending -= n * batch
            yield buckets.pop(key)
        while buckets and pending > max_pending_tokens:
            (width, slots), rows = buckets.popitem(last=False)
            pending -= (width + sum(slots)) * len(rows)
            yield rows
    yield from buckets.values()


def _clock(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


@torch.no_grad()
def _predict_batch(m, tok, pin, rows, eos):
    device = m.bos.device
    x = torch.tensor([r["prompt"] for r in rows], device=device, dtype=torch.long)
    options = [
        torch.tensor([r["options"][j] for r in rows], device=device, dtype=torch.long)
        for j in range(len(rows[0]["options"]))
    ]
    start = _clock(device)
    ctx = inference.prefill(m, x, [r["seed"] for r in rows])
    if options:
        decision, scores = inference.choose(m, ctx, options, pin["normalization"])
        elapsed = _clock(device) - start
        results = [
            dict(choice=j, text=r["labels"][j], nll=loss)
            for r, j, loss in zip(rows, decision.tolist(), scores.tolist(), strict=True)
        ]
        ttft = None
        billed = None
    else:
        first = []
        tokens, stopped, billed = inference.generate(
            m, ctx, pin["limit"], eos, first_block=lambda: first.append(_clock(device) - start)
        )
        elapsed = _clock(device) - start
        ttft = first[0]
        results = [
            dict(text=tok.decode(seq, skip_special_tokens=False), tokens=len(seq), eos=stop)
            for seq, stop in zip(tokens, stopped, strict=True)
        ]
    predictions = [
        dict(id=r["id"], request=r["request"], **result)
        for r, result in zip(rows, results, strict=True)
    ]
    stats = dict(
        batch=len(rows), prompt=x.size(1), seconds=elapsed, ttft=ttft, scheduled_slots=billed
    )
    return predictions, stats


def _track(identity):
    track = identity["track"]
    check(track in ("base", "post") and is_hash(identity["checkpoint"]), "unknown track")
    post = identity.get("post_training")
    if track == "base":
        check(post is None, "unexpected post-training")
    else:
        check(
            isinstance(post, dict)
            and all(is_hash(post.get(k)) for k in ("base_checkpoint", "data", "protocol"))
            and post["base_checkpoint"] != identity["checkpoint"]
            and type(post.get("tokens")) is int
            and post["tokens"] > 0,
            "unverified post-training",
        )
    return dict(track=track, checkpoint=identity["checkpoint"], post_training=post)


def predict_export(
    m,
    *,
    registry,
    registry_sha256,
    suite,
    export_sha256,
    template,
    stream,
    tokenizer,
    identity,
    batch,
    eos,
):
    """Evaluate a single already authorized export. Return private predictions and timings."""
    from tokenizers import Tokenizer

    track = _track(identity)
    pin = export_pin(registry, registry_sha256, suite, export_sha256)
    _artifact(tokenizer, TOKENIZER)
    _artifact(template, pin["template_sha256"])
    check(
        batch in (1, 8) and not m.training and type(eos) is int and 0 <= eos < m.cfg.text_vocab,
        "invalid benchmark execution",
    )
    tok = Tokenizer.from_str(tokenizer.decode("utf-8"))
    predictions = []
    timings = []
    for rows in _batches(stream, pin, tok, batch):
        result, stats = _predict_batch(m, tok, pin, rows, eos)
        predictions.extend(result)
        timings.append(stats)
    check(len(predictions) == pin["count"], "incomplete predictions")
    return dict(
        **track,
        registry=registry_sha256,
        pin=pin,
        tokenizer=TOKENIZER,
        batch=batch,
        eos=eos,
        device=torch.cuda.get_device_name(m.bos.device) if m.bos.is_cuda else "cpu",
        predictions=sorted(predictions, key=lambda p: p["id"]),
        timings=timings,
    )


def import_scores(prediction, receipt_bytes, *, receipt_sha256):
    """Accept only complete results from the separately reviewed pinned scorer."""
    _artifact(receipt_bytes, receipt_sha256)
    receipt = _json(receipt_bytes)
    pin = prediction["pin"]
    check(
        receipt["prediction_sha256"] == digest(prediction)
        and receipt["scorer_sha256"] == pin["scorer_sha256"]
        and receipt["revision"] == pin["scorer"]["revision"]
        and receipt["export_sha256"] == pin["export_sha256"],
        "unmatched scorer receipt",
    )
    if pin["mode"] == "isolated_code":
        runner = receipt["runner"]
        check(
            is_hash(pin.get("runner_sha256"))
            and runner["image_sha256"] == pin["runner_sha256"]
            and runner["network"] is False
            and runner["read_only"] is True
            and runner["non_root"] is True
            and runner["isolated"] is True,
            "missing isolated runner receipt",
        )
    scores = receipt["items"]
    keys = [p["id"] for p in prediction["predictions"]]
    check(
        len(keys) == len(set(keys)) == len(scores) == pin["count"]
        and sorted(str(s["id"]) for s in scores) == sorted(keys),
        "incomplete official scores",
    )
    check(
        all(type(s["credit"]) in (int, float) and 0 <= s["credit"] <= 1 for s in scores),
        "invalid normalized credits",
    )
    metrics = receipt["official"]
    check(
        metrics and all(type(v) in (float, int) and math.isfinite(v) for v in metrics.values()),
        "missing official metrics",
    )
    runtime = sum(t["seconds"] for t in prediction["timings"])
    correct = sum(s["credit"] == 1 for s in scores)
    gpu = prediction["device"] != "cpu"
    return dict(
        suite=pin["id"],
        export_sha256=pin["export_sha256"],
        scorer_sha256=pin["scorer_sha256"],
        track=prediction["track"],
        checkpoint=prediction["checkpoint"],
        count=len(keys),
        official=metrics,
        mean_credit=sum(s["credit"] for s in scores) / len(scores),
        full_credit=correct,
        gpu_seconds_per_full_credit=runtime / correct if gpu and correct else None,
        batch_limit=prediction["batch"],
        observed_batch_sizes=sorted({t["batch"] for t in prediction["timings"]}),
    )
