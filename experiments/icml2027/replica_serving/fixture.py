"""Exact within-shape CPU replay, plus a separate monolithic batch comparison."""

import hashlib
import json
import os

import torch

from controls import Control, meter, preset
from evaluation import inference
from resident_cache.storage import require

from .layout import FAMILIES, NEW_IDS, collect, order, payload
from .reader import Reader

SEED = 2147471113
WIDTH = 512


def _digest(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode("ascii")).hexdigest()


def _serve(model, ids, seeds):
    ctx = inference.prefill(model, ids[:, :-NEW_IDS], seeds=seeds)
    marks = []
    rows, ended, count = inference.generate(
        model, ctx, NEW_IDS, first_block=lambda: marks.append(1)
    )
    require(not any(ended) and count == NEW_IDS * len(ids) and marks == [1], "partial request")
    return rows


def _bits(t):
    return t.contiguous().reshape(-1).view(torch.uint8)


def _shard(native, part, local, element):
    capacity = local.size(1)
    replica = Reader(native, capacity)
    n = len(local)
    size = payload(native.cfg, local_batch=n, span=capacity, bytes_per_element=element)
    full = native.commit(local)
    staged = replica.commit(local)
    require(
        torch.equal(_bits(full.last), _bits(staged.last))
        and torch.equal(_bits(full.mass), _bits(staged.mass))
        and staged.length == full.length == capacity,
        "different endpoint at matched shape",
    )
    del full, staged
    standard = _serve(native, local, part.seeds)
    observed = _serve(replica, local, part.seeds)
    tally = {}
    repeated = _serve(meter.instrument(replica, tally), local, part.seeds)
    tail = 0 if native.cfg.family == "dense" else 31
    peak = size + tail * (size // capacity)
    require(
        repeated == observed == standard
        and tally["committed_tokens"] == local.numel()
        and tally["kv_host_bytes"] == peak
        and tally["kv_device_bytes"] == 0
        and replica.counts["allocations"] == 3 * 2 * native.cfg.layers
        and replica.counts["allocated_bytes"] == replica.counts["written_bytes"] == 3 * size
        and replica.counts["requests"] == 3
        and replica.counts["committed_tokens"] == 3 * local.numel(),
        "reader, meter or native replay mismatch",
    )
    return observed, size, peak


def compare(family, precision, batch):
    require(family in FAMILIES and precision in ("fp32", "bf16"), "unregistered fixture")
    require(
        os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        and torch.get_num_threads() == 1
        and torch.get_default_device().type == "cpu"
        and not torch.cuda.is_initialized(),
        "offline CPU fixture only",
    )
    parts = order(batch, SEED)
    cfg = preset("tiny", family, layers=2, d_model=16, n_heads=2, kv_heads=2, ffn=32)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(7719)
        base = Control(cfg).eval()
        ids = torch.randint(cfg.text_vocab, (batch, WIDTH))
    bf16 = precision == "bf16"
    with (
        torch.inference_mode(),
        torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16, cache_enabled=False),
    ):
        # The CPU fixture reuses the immutable weights sequentially. No speed evidence.
        monolithic = _serve(base, ids, tuple(s for p in parts for s in p.seeds))
        runs = [_shard(base, p, ids[list(p.rows)], 2 if bf16 else 4) for p in parts]
        answers = collect(
            [(p, row[0]) for p, row in zip(parts, runs, strict=True)],
            batch=batch,
            seed=SEED,
            vocab=cfg.text_vocab,
        )
    require(len({row[1:] for row in runs}) == 1, "unbalanced capacity")
    _, size, peak = runs[0]
    pairs = list(zip(monolithic, answers, strict=True))
    differences = [sum(a != b for a, b in zip(x, y, strict=True)) for x, y in pairs]
    return dict(
        family=family,
        precision=precision,
        batch=batch,
        partitions=len(parts),
        per_partition_kv_bytes=size,
        per_partition_peak_kv_bytes=peak,
        matched_shape_ids=batch * NEW_IDS,
        matched_shape_native_and_meter_equal=True,
        monolithic_rows_different=sum(d > 0 for d in differences),
        monolithic_ids_different=sum(differences),
        monolithic_sha256=_digest(monolithic),
        assembled_sha256=_digest(answers),
    )


def run():
    cells = []
    for family in FAMILIES:
        for precision in ("fp32", "bf16"):
            for batch in (1, 8):
                cells.append(compare(family, precision, batch))
    return dict(
        version="cpu-replica-output-v1",
        hardware_qualified=False,
        torch=str(torch.__version__),
        span=WIDTH,
        new_ids=NEW_IDS,
        cells=cells,
    )


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, indent=2, allow_nan=False))
