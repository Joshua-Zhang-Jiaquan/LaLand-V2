"""Measure a batch from encoded CPU rows through decoded CPU answers."""

from dataclasses import replace
import math
import time

import torch

from benchmarks.verify import check
from evaluation import benchmark, inference
from .protocol import verify_release

SCOPE = "encoded-host-rows-through-decoded-host-answers-v1"


def verified_encoder(encoder, fixture, tokenizer_bytes):
    """Rebuild the exact live tokenizer from the reviewed bytes before reading the stream."""
    if fixture and tokenizer_bytes is None:
        return encoder
    check(type(tokenizer_bytes) is bytes, "missing tokenizer bytes")
    benchmark._artifact(tokenizer_bytes, encoder.tokenizer_sha256)
    from tokenizers import Tokenizer

    return replace(encoder, tokenizer=Tokenizer.from_str(tokenizer_bytes.decode("utf-8")))


def clock(devices):
    for dev in devices:
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
    return time.perf_counter()


def run_batches(stream, spec, encoder, batch, devices, run):
    """The clocks bracket input transfer, generation or scoring, output transfer and decode."""
    predictions, timings = [], []
    for rows in benchmark._batches(stream, spec, encoder.tokenizer, batch):
        for r in rows:
            reserve = max(map(len, r["options"]), default=spec["limit"])
            check(
                len(r["prompt"]) + reserve <= encoder.context
                and all(
                    type(i) is int and 0 <= i < encoder.text_vocab
                    for seq in [r["prompt"], *r["options"]]
                    for i in seq
                ),
                "input exceeds capacity",
            )
        start = clock(devices)
        results, billed, first = run(rows, lambda: clock(devices) - start)
        elapsed = clock(devices) - start
        check(
            math.isfinite(elapsed) and elapsed > 0 and (first is None or 0 <= first <= elapsed),
            "invalid completion timing",
        )
        timings.append(
            dict(
                seconds=elapsed,
                batch=len(rows),
                prompt=len(rows[0]["prompt"]),
                scheduled_slots=billed,
                ttft=first,
            )
        )
        predictions.extend(
            dict(id=r["id"], request=r["request"], **out)
            for r, out in zip(rows, results, strict=True)
        )
    check(len(predictions) == spec["count"], "incomplete predictions")
    return dict(
        timing_scope=SCOPE,
        gpus=sum(dev.type == "cuda" for dev in devices),
        predictions=sorted(predictions, key=lambda r: r["id"]),
        timings=timings,
    )


def _batch(m, rows, encoder, spec, elapsed):
    device = m.bos.device
    x = torch.tensor([r["prompt"] for r in rows], device=device, dtype=torch.long)
    options = [
        torch.tensor([r["options"][j] for r in rows], device=device, dtype=torch.long)
        for j in range(len(rows[0]["options"]))
    ]
    ctx = inference.prefill(m, x, [r["seed"] for r in rows])
    if options:
        choice, scores = inference.choose(m, ctx, options, spec["normalization"])
        return (
            [
                dict(choice=j, text=row["labels"][j], nll=nll)
                for row, j, nll in zip(rows, choice.tolist(), scores.tolist(), strict=True)
            ],
            None,
            None,
        )
    first = []
    tokens, stopped, billed = inference.generate(
        m, ctx, spec["limit"], encoder.eos, first_block=lambda: first.append(elapsed())
    )
    answers = [
        dict(
            text=encoder.tokenizer.decode(seq, skip_special_tokens=False), tokens=len(seq), eos=stop
        )
        for seq, stop in zip(tokens, stopped, strict=True)
    ]
    return answers, billed, first[0]


@torch.inference_mode()
def predict_candidate(
    m,
    *,
    identity,
    variant,
    prepared,
    registry,
    trusted_sha256,
    encoder,
    stream,
    batch,
    fixture=False,
    tokenizer_bytes=None,
):
    """Run an independently authenticated internal model and tokenizer on request bytes only."""
    track = benchmark._track(identity)
    spec = verify_release(variant, prepared, registry=registry, trusted_sha256=trusted_sha256)
    check(
        track["track"] == spec["protocol"]["track"]
        and type(batch) is int
        and batch in (1, 8)
        and type(fixture) is bool
        and all(not module.training for module in m.modules()),
        "invalid candidate mode or track",
    )
    check(
        all(
            getattr(encoder, k) == prepared[k]
            for k in ("text_vocab", "tokenizer_sha256", "context", "eos")
        )
        and encoder.text_vocab == m.cfg.text_vocab
        and encoder.context <= m.cfg.max_seq
        and (fixture or encoder.tokenizer_sha256 == benchmark.TOKENIZER),
        "unmatched candidate tokenizer or capacity",
    )
    encoder = verified_encoder(encoder, fixture, tokenizer_bytes)
    device = m.bos.device
    check(
        device.type == ("cpu" if fixture else "cuda")
        and all(t.device == device for t in (*m.parameters(), *m.buffers())),
        "one device required",
    )
    name = "cpu" if fixture else torch.cuda.get_device_name(device)
    check(fixture or "H100" in name, "H100 required")
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=not fixture):
        result = run_batches(
            stream,
            spec,
            encoder,
            batch,
            [device],
            lambda rows, elapsed: _batch(m, rows, encoder, spec, elapsed),
        )
    return dict(
        **track,
        **result,
        registry=trusted_sha256,
        pin=spec,
        tokenizer=encoder.tokenizer_sha256,
        batch=batch,
        eos=encoder.eos,
        device=name,
        fixture=fixture,
    )
