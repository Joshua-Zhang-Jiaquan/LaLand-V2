"""Sixteen-K development serving wrapper for an already verified, isolated worker."""

import hashlib
import math
from pathlib import Path
import statistics

import numpy as np
import torch

from data import PANEL, TOKENIZER, check
from evaluate import DOMAINS
from evaluation import serving, inference
from evaluation.long_context import digest, is_hash

VERSION = "finalist-16k-cost-v1"
WIDTH = 16384
OUTPUT = 256
REPEATS = 5
WARMUPS = 1
SEED = 2027
# One request from each language/domain, then two per domain.
_GROUPS = tuple(((d, 0),) for d in range(4)) + (tuple((d, j) for d in range(4) for j in range(2)),)


def policy():
    return dict(
        version=VERSION,
        serving=serving.VERSION,
        panel=PANEL,
        tokenizer=TOKENIZER,
        domains=list(DOMAINS),
        groups=[[list(item) for item in g] for g in _GROUPS],
        span=WIDTH,
        output=OUTPUT,
        repeats=REPEATS,
        warmups=WARMUPS,
        seeds=[SEED + 100 * i for i in range(len(_GROUPS))],
        references=None,
        weight="two-equal-batch-means-with-prefill",
    )


def source_id():
    return digest(
        {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (Path(__file__), Path(serving.__file__), Path(inference.__file__))
        }
    )


def _batches(panel):
    check(
        isinstance(panel, np.ndarray)
        and panel.dtype == np.dtype("<u4")
        and panel.shape == (4, 64, 16896)
        and panel.flags.c_contiguous
        and hashlib.sha256(panel).hexdigest() == PANEL,
        "unverified development panel",
    )
    return [
        torch.from_numpy(np.stack([panel[d, j, :WIDTH] for d, j in group]).astype("int64"))
        for group in _GROUPS
    ]


def _cell(x, seed):
    batch = len(x)
    return digest(
        dict(
            version=serving.VERSION,
            full=serving._tensor_identity(x),
            target=None,
            batch=batch,
            span=WIDTH,
            limit=OUTPUT,
            seeds=[(seed + i * 1000003) % 2**32 for i in range(batch)],
            warmups=WARMUPS,
            repeats=REPEATS,
        )
    )


def _make(batches):
    return dict(
        policy=digest(policy()),
        source=source_id(),
        cells=[_cell(x, s) for x, s in zip(batches, policy()["seeds"], strict=True)],
    )


def workload(panel):
    """Compute the five serving commitments once on CPU before any model is timed."""
    return _make(_batches(panel))


def validate(manifest):
    check(
        manifest["policy"] == digest(policy())
        and manifest["source"] == source_id()
        and len(manifest["cells"]) == len(_GROUPS)
        and len(set(manifest["cells"])) == len(_GROUPS)
        and all(is_hash(v) for v in manifest["cells"]),
        "invalid serving manifest",
    )
    return digest(manifest)


@torch.inference_mode()
def measure(model, panel, *, checkpoint, expected_workload):
    """No checkpoint discovery. The caller authenticates the loaded model against its receipt."""
    batches = _batches(panel)
    manifest = _make(batches)
    check(
        validate(manifest) == expected_workload and is_hash(checkpoint), "different serving input"
    )
    device = model.bos.device
    check(
        not model.training
        and device.type == "cuda"
        and "H100" in torch.cuda.get_device_name(device)
        and torch.cuda.is_bf16_supported(),
        "requires an isolated H100 BF16 evaluator",
    )
    cells = [
        serving.measure(
            model,
            x.to(device),
            checkpoint=checkpoint,
            warmups=WARMUPS,
            repeats=REPEATS,
            limit=OUTPUT,
            seed=s,
        )
        for x, s in zip(batches, policy()["seeds"], strict=True)
    ]
    out = dict(split="development", checkpoint=checkpoint, workload=expected_workload, cells=cells)
    score(out, checkpoint=checkpoint, manifest=manifest)
    return out


def score(record, *, checkpoint, manifest):
    check(
        record["split"] == "development"
        and record["workload"] == validate(manifest)
        and record["checkpoint"] == checkpoint
        and is_hash(checkpoint),
        "changed serving identity",
    )
    cells = record["cells"]
    check(len(cells) == len(_GROUPS), "incomplete serving comparison")
    hw = cells[0]["hardware"]
    check(
        "H100" in hw["device"]
        and hw["gpus"] == 1
        and hw["precision"] == "bf16"
        and bool(hw["torch"])
        and bool(hw["cuda"]),
        "unsupported serving hardware",
    )
    prices = {1: [], 8: []}
    latency = []
    for group, pin, cell in zip(_GROUPS, manifest["cells"], cells, strict=True):
        batch = len(group)
        samples = cell["samples"]
        check(
            cell["version"] == serving.VERSION
            and cell["checkpoint"] == checkpoint
            and cell["workload"] == pin
            and cell["batch"] == batch
            and cell["span"] == WIDTH
            and cell["output_tokens"] == OUTPUT
            and cell["request_tokens"] == WIDTH - OUTPUT
            and cell["hardware"] == hw
            and cell["warmups"] == WARMUPS
            and cell["repeats"] == len(samples) == REPEATS
            and is_hash(cell["output_sha256"]),
            "changed serving cell or hardware",
        )
        for sample in samples:
            check(
                math.isclose(
                    sample["request_seconds"],
                    sample["prompt_seconds"] + sample["generation_seconds"],
                    rel_tol=1e-9,
                    abs_tol=1e-9,
                ),
                "inconsistent request clock",
            )
        result = serving.summary(samples, batch, OUTPUT, None, True)
        check(
            result == cell["summary"] and result["gpu_seconds_per_token"] > 0,
            "changed serving summary",
        )
        prices[batch].append(result["gpu_seconds_per_token"])
        latency.append({k: result[k] for k in ("ttft", "request_seconds", "generation_seconds")})
    means = {str(b): statistics.fmean(p) for b, p in prices.items()}
    return dict(
        checkpoint=checkpoint,
        hardware=hw,
        by_batch=means,
        seconds_per_token=statistics.fmean(means.values()),
        latency=latency,
    )
