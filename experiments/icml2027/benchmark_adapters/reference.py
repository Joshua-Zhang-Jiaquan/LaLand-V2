"""Text-only causal counterpart for the locked benchmark export.

The caller authenticates an offline snapshot and loads the model. This adapter
does not download or load anything, nor does it execute a benchmark scorer.
"""

import re
import time

import torch

from benchmarks.verify import check
from evaluation import benchmark
from .render import fingerprint
from .protocol import verify_release


def reference_pin(pins, track):
    """Mirror the locked track names without importing legacy scorer dependencies."""
    check(
        type(pins) is dict and track in ("base", "post") and track in pins,
        "independent reference pin missing",
    )
    seen = set()
    for name, pin in pins.items():
        model = "Qwen/Qwen3.5-35B-A3B" + ("-Base" if name == "base" else "")
        check(
            name in ("base", "post")
            and type(pin) is dict
            and set(pin) == {"model", "revision", "checkpoint"}
            and pin["model"] == model
            and type(pin["revision"]) is str
            and re.fullmatch("[0-9a-f]{40}|[0-9a-f]{64}", pin["revision"])
            and fingerprint(pin["checkpoint"])
            and pin["checkpoint"] not in seen,
            "invalid or reused reference pin",
        )
        seen.add(pin["checkpoint"])
    return pins[track]


def _distribution(ref, prompts, width):
    """The last width logits predict exactly the requested continuation positions."""
    inputs = ref.inputs(prompts)
    logits = ref.model(**inputs, use_cache=False, logits_to_keep=width).logits
    check(
        logits.ndim == 3
        and logits.shape[:2] == (len(prompts), width)
        and logits.size(-1) >= ref.text_vocab,
        "ambiguous causal output",
    )
    text_logits = logits[..., : ref.text_vocab].float()
    check(bool(torch.isfinite(text_logits).all()), "nonfinite reference logits")
    return text_logits.log_softmax(dim=-1)


@torch.inference_mode()
def choices(ref, rows):
    """Use the same literal labels and summed continuation NLL as the candidate."""
    prompts = [r["prompt"] for r in rows]
    lengths = tuple(map(len, rows[0]["options"]))
    check(
        len(lengths) >= 2
        and min(lengths) > 0
        and all(
            len(r["prompt"]) == len(prompts[0]) and tuple(map(len, r["options"])) == lengths
            for r in rows
        ),
        "mixed lengths in aligned option batch",
    )
    if max(lengths) == 1:
        logp = _distribution(ref, prompts, 1)[:, 0]
        index = [[o[0] for o in r["options"]] for r in rows]
        scores = -logp.gather(1, torch.tensor(index, device=logp.device))
    else:
        values = []
        for j, width in enumerate(lengths):
            suffix = [r["options"][j] for r in rows]
            partial = [x + y[:-1] for x, y in zip(prompts, suffix, strict=True)]
            logp = _distribution(ref, partial, width)
            index = torch.tensor(suffix, device=logp.device)[..., None]
            values.append(-logp.gather(-1, index).squeeze(-1).sum(dim=1))
        scores = torch.stack(values, dim=1)
    check(bool(torch.isfinite(scores).all()), "nonfinite option NLL")
    return [
        dict(choice=i, text=row["labels"][i], nll=losses)
        for row, i, losses in zip(rows, scores.argmin(-1).tolist(), scores.tolist(), strict=True)
    ]


def _decode(ref, rows, tok, limit, eos):
    prompts = [r["prompt"] for r in rows]
    raw = ref.generate(prompts, limit=limit, eos=eos, documents=None, seed=0)
    result = []
    for row, tokens in zip(rows, raw, strict=True):
        check(
            0 < len(tokens) <= limit
            and all(type(t) is int and 0 <= t < ref.text_vocab for t in tokens)
            and eos not in tokens[:-1]
            and (tokens[-1] == eos or len(tokens) == limit),
            "invalid generated sequence",
        )
        stopped = tokens[-1] == eos
        answer = tokens[:-1] if stopped else tokens
        result.append(
            dict(
                text=tok.decode(answer, skip_special_tokens=False), tokens=len(answer), eos=stopped
            )
        )
    return result, len(rows) * max(map(len, raw))


def _clock(devices):
    for dev in devices:
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
    return time.perf_counter()


@torch.inference_mode()
def predict_reference(
    ref,
    *,
    snapshot,
    variant,
    prepared,
    registry,
    trusted_sha256,
    encoder,
    stream,
    batch,
    fixture=False,
):
    """Evaluate a separately verified local Qwen reference or a CPU-only synthetic double.

    snapshot is the model/revision/checkpoint record from the independent local
    snapshot audit. No grade stream is accepted. CPU fixtures are ineligible for cost.
    """
    spec = verify_release(variant, prepared, registry=registry, trusted_sha256=trusted_sha256)
    protocol = spec["protocol"]
    track = protocol["track"]
    check(reference_pin(protocol.get("references"), track) == snapshot, "reference mismatch")
    check(
        type(batch) is int and batch in (1, 8) and not ref.model.training, "invalid batch or mode"
    )
    check(
        all(
            getattr(encoder, key) == prepared[key]
            for key in ("context", "tokenizer_sha256", "text_vocab", "eos")
        )
        and encoder.text_vocab == ref.text_vocab
        and encoder.tokenizer_sha256 == protocol.get("reference_tokenizer_sha256"),
        "unmatched reference tokenizer",
    )
    devices = sorted({p.device for p in ref.model.parameters()}, key=str)
    check(devices and ref.device in devices and type(fixture) is bool, "unknown reference hardware")
    if fixture:
        check(all(d.type == "cpu" for d in devices), "synthetic fixtures must be CPU only")
        device = "cpu"
    else:
        check(
            all(d.type == "cuda" for d in devices)
            and all(
                p.dtype == torch.bfloat16 for p in ref.model.parameters() if p.is_floating_point()
            ),
            "BF16 only, no reference offload",
        )
        names = {torch.cuda.get_device_name(d) for d in devices}
        check(len(names) == 1 and "H100" in next(iter(names)), "unmatched accelerator types")
        device = names.pop()
    predictions, timings = [], []
    for rows in benchmark._batches(stream, spec, encoder.tokenizer, batch):
        for r in rows:
            reserve = max(map(len, r["options"]), default=spec["limit"])
            check(
                len(r["prompt"]) + reserve <= encoder.context
                and all(
                    0 <= i < encoder.text_vocab for s in [r["prompt"], *r["options"]] for i in s
                ),
                "reference input exceeds capacity",
            )
        start = _clock(devices)
        if spec["mode"] == "choice":
            results, billed = choices(ref, rows), None
        else:
            results, billed = _decode(ref, rows, encoder.tokenizer, spec["limit"], encoder.eos)
        elapsed = _clock(devices) - start
        # The existing reference decoder returns only the final batch. Do not infer TTFT.
        timings.append(
            dict(
                seconds=elapsed,
                batch=len(rows),
                prompt=len(rows[0]["prompt"]),
                scheduled_slots=billed,
                ttft=None,
            )
        )
        predictions.extend(
            dict(id=r["id"], request=r["request"], **out)
            for r, out in zip(rows, results, strict=True)
        )
    check(len(predictions) == spec["count"], "incomplete reference predictions")
    return dict(
        **snapshot,
        track=track,
        post_training=None,
        fixture=fixture,
        registry=trusted_sha256,
        pin=spec,
        tokenizer=encoder.tokenizer_sha256,
        batch=batch,
        eos=encoder.eos,
        device=device,
        gpus=0 if fixture else len(devices),
        predictions=sorted(predictions, key=lambda line: line["id"]),
        timings=timings,
    )
