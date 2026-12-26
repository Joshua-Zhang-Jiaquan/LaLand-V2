"""Replay the same step on eight H100s with two layouts, without saving weights."""

import gc
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import import1250 as lineage
import torch
import torch.distributed as dist
from laland.hl_checkpoint import gather, publish, rank, together, world
from laland.hl_config import digest
from laland.hl_data import Corpus
from laland.hl_parallel import initialize
from laland.hl_train import continuation, instance, update

require = lineage.require


def gradients(path, corpus, dev, target, micro):
    manifest = lineage.original(path, "iterative")
    run = manifest["run"]
    lineage.compatible(run["target"], target)
    require(run["layout"]["micro"] == micro and run["data"] == corpus.digest, "bad input")
    saved = together(lambda: continuation(path, run, corpus, resume=True))
    options = SimpleNamespace(
        variant="iterative", seed=42, resume=path, parent=None, foundation=None
    )
    model, _, ddp, opt, teacher, pca, start, cursor, tokens = instance(
        options, run["config"], dev, corpus, run, saved
    )
    require((start, cursor, tokens) == (2000, 256000, 1048576000), "bad restore")
    pieces = [
        dict(p, acc=j // (8 * micro))
        for j in range(rank(), 128, 8)
        for p in corpus.window(cursor + j)
    ]
    keys = [(p["document"], p["offset"], p["ids"].tolist(), p["active"].tolist()) for p in pieces]
    batch = digest(gather(digest(keys)))
    metrics = update(model, ddp, opt, teacher, pca, dev, run, pieces, 2001)
    # DDP reduces before clipping. All workers participate in both updates.
    grads = (
        {name: p.grad.detach().cpu() for name, p in model.named_parameters() if p.grad is not None}
        if rank() == 0
        else {}
    )
    return metrics, grads, batch


def compare(a, b):
    before, x, key = a
    after, y, other = b
    require(key == other and x and x.keys() == y.keys(), "batch or parameter mismatch")
    for k in ("lr_L", "lr_H", "active_targets"):
        require(before[k] == after[k], "update changed")
    error = norm = 0.0
    for name in x:
        for u, v in zip(
            x[name].reshape(-1).split(1 << 20), y[name].reshape(-1).split(1 << 20), strict=True
        ):
            error += float((u - v).square().sum())
            norm += float(u.square().sum())
    require(norm > 0 and math.isfinite(norm), "invalid gradient")
    relative = math.sqrt(error / norm)
    delta = abs(before["ce"] - after["ce"])
    require(relative <= 0.03 and delta <= 0.001, f"gradient error {relative}, CE delta {delta}")
    return dict(
        step=2001,
        tensors=len(x),
        active_targets=before["active_targets"],
        relative_gradient_error=relative,
        absolute_ce_delta=delta,
        original_norms=before["grad"],
        migrated_norms=after["grad"],
    )


def main(root, store):
    device, target = initialize()
    require(world() == 8, "eight ranks required")
    total = torch.cuda.get_device_properties(device).total_memory
    torch.cuda.set_per_process_memory_fraction(71.25 * 2**30 / total, device)
    corpus = Corpus(store)
    a = gradients(lineage.ROOT / "a06/I/iterative/step-00002000", corpus, device, target, 16)
    gc.collect()
    torch.cuda.empty_cache()
    b = gradients(root / "iterative/step-00002000", corpus, device, target, 8)
    together(lambda: publish(root / "gradient.json", compare(a, b)), True)


if __name__ == "__main__":
    try:
        main(Path(sys.argv[1]), Path(sys.argv[2]))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
