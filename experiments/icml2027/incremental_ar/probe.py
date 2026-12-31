"""Short paired greedy decode probe on a private checkpoint. No benchmark inputs."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import time

import torch

from controls.meter import instrument
from distant_sums.panel import check
from distant_sums.reader import load
from prepared_inference.replica import _make

from .reader import Incremental, decode


def fixture(model, batch, length):
    check(type(batch) is int and batch in (1, 8), "probe batch")
    check(
        type(length) is int
        and length >= 128
        and length % 32 == 0
        and length + 32 <= model.cfg.max_seq,
        "probe prompt length",
    )
    # Duplicate history and a repeated lexical key exercise the real pointer.
    generator = torch.Generator().manual_seed(94387)
    ids = torch.randint(model.cfg.text_vocab, (batch, length), generator=generator)
    ids[:, 16:32] = ids[:, :16]
    ids[:, 32:48] = ids[:, :16]
    ids[:, -8:] = ids[:, :8]
    return ids.to(model.bos.device)


def _time(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


@torch.inference_mode()
def consistency(model, state):
    # The native reader predicts every current slot from its legal prefix.
    # Score the same clamped outputs in a separate, single full-block pass.
    reference = model.predict(state, return_state=True)
    tokens = reference[1][:, None]
    offset = state.keys.size(1) * 16
    rot = model.rotation(tokens, offset)
    plan, bank, _, _, _ = model.prepare(
        tokens, rot, False, False, state, seeds=42, read_only=True
    )
    h, _, _ = model.denoise(tokens, None, rot, plan, bank)
    measures = []

    def observe(i, got):
        expected = model.score_slots(h, bank, (slice(None), 0, i))
        diff = got - expected
        measures.append(
            torch.stack(
                (
                    diff.abs().amax(),
                    diff.square().mean().sqrt(),
                    0.5 * (expected.softmax(-1) - got.softmax(-1)).abs().sum(-1).amax(),
                )
            )
        )

    result = decode(model, state, observer=observe, return_state=True)
    same = bool(torch.equal(reference[1], result[1]))
    equal_pages = bool(torch.equal(reference[2], result[2]))
    maximum = torch.stack(measures).amax(0)
    check(
        len(measures) == 32 and torch.isfinite(maximum).all(),
        "incomplete or nonfinite decode",
    )
    check(equal_pages, "retrieval disagreement")
    same_commit = all(
        torch.equal(getattr(reference[4], k), getattr(result[4], k))
        for k in ("last", "index", "full")
    )
    return dict(
        compared_slots=32 * len(tokens),
        same_tokens=same,
        same_pages=equal_pages,
        same_carry_sample=same_commit,
        max_abs=float(maximum[0]),
        max_slot_rms=float(maximum[1]),
        max_total_variation=float(maximum[2]),
        mass_error=float((result[3] - reference[3]).abs()),
        agreement_count=int((reference[1] == result[1]).sum()),
    )


@torch.inference_mode()
def measure(model, batch, length, repeats):
    check(
        type(repeats) is int and repeats >= 2 and repeats % 2 == 0, "even repetitions"
    )
    prompt = fixture(model, batch, length)
    device = prompt.device
    count = len(prompt)
    state = None
    # Limit initial prefill memory on a laptop or shared login node.
    for part in prompt.split(1024, 1):
        state = model.commit(part, state)
    numbers = consistency(model, state)
    out = dict(batch=batch, length=length, positions=32, consistency=numbers)
    if not (numbers["same_tokens"] and numbers["same_carry_sample"]):
        return dict(out, status="greedy disagreement")
    reference = model.predict(state, return_state=True)[1]
    meter = {}
    result = instrument(Incremental(model), meter).predict(state, return_state=True)
    check(
        torch.equal(reference, result[1])
        and meter["index_queries"] == count
        and meter["inserted_pages"] == count * 2
        and meter["committed_tokens"] == count * 32
        and meter["vocab_positions"] == count * 32
        and meter["body_positions_per_layer"] == count * 32,
        "metered execution disagreement",
    )
    del result
    wrappers = (model, Incremental(model))
    times = [[], []]
    for trial in range(-1, repeats):
        # Time both orders equally. Start from the same unmodified prefix.
        for i in (0, 1) if trial % 2 == 0 else (1, 0):
            t0 = _time(device)
            response = wrappers[i].predict(state, return_state=True)
            elapsed = _time(device) - t0
            if not torch.equal(response[1], reference):
                return dict(out, status="timed output mismatch")
            if trial >= 0:
                times[i].append(elapsed)
            del response
    return dict(
        out,
        status="measured",
        native_seconds=times[0],
        incremental_seconds=times[1],
        median_ratio=median(times[0]) / median(times[1]),
        block_kv_bytes=meter["block_kv_peak_bytes"],
        queries=meter["index_queries"],
        result_sha256=sha256(
            reference.cpu().numpy().astype("<u4").tobytes()
        ).hexdigest(),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--expected", required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--length", type=int, default=1024)
    p.add_argument("--batch", type=int, nargs="+", default=[1, 8])
    p.add_argument("--repeats", type=int, default=4)
    args = p.parse_args()
    check(args.length <= 16352, "short 16K-stage diagnostic only")
    if args.device == "cpu":
        torch.set_num_threads(1)
    reader, identity = load(args.checkpoint, args.expected, 16384)
    check(
        identity["cycle"] == 4
        and sum(p.numel() for p in reader.parameters()) == 200693283
        and sum(p.numel() for p in reader.parameters() if p.requires_grad) == 200526883,
        "unreviewed reader",
    )
    # Prepare both arms of this same-weight diagnostic in precisely the same
    # way. This timing is decode-only and excludes replica construction.
    m, layout = _make(reader)
    del reader
    with (
        torch.inference_mode(),
        torch.autocast(args.device, dtype=torch.bfloat16, cache_enabled=False),
    ):
        m.to(args.device)
        measurements = [measure(m, b, args.length, args.repeats) for b in args.batch]
    print(
        json.dumps(
            dict(
                identity=identity,
                device=args.device,
                torch=str(torch.__version__),
                threads=torch.get_num_threads(),
                replica_tensor_bytes=layout.additional_storage_bytes,
                workload="synthetic-greedy-decode-including-one-clean-commit",
                precision="prepared-bfloat16",
                results=measurements,
            ),
            indent=2,
            allow_nan=False,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
