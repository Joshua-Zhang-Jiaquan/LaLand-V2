"""Full-width CPU forward/backward on synthetic rows with the pinned frozen teacher.

No optimizer step, training data access or promotion. Use one process per arm.
"""

import argparse
import math
import os
from pathlib import Path

import torch

from analysis_dev.screens import screen_origin, TRAINERS, SUBJECT
from ops import latent_train
from ops.controller import digest, read, require, save, train_module, validate_spec
from training.config import Recipe, identity
from training.objective import inputs, combine, Batch
from training.targets import Targets, load_teacher
from .matrix import catalog, experiment, TEACHER_DIGEST

LABELS = ("23-latent", "24-latent-persistent")


class TinyBundle:
    def __init__(self, vocab, width=96):
        g = torch.Generator(device="cpu").manual_seed(104729)
        self.ids = torch.randint(vocab, (4, width), generator=g)
        self.answers = torch.zeros_like(self.ids, dtype=torch.bool)
        self.answers[3, 64:68] = True
        self.ids[3, 64:68] = self.ids[3, :4]
        self.rows = [{"answers": []} for _ in range(3)] + [{"answers": [(64, 68)]}]

    def get(self, i):
        return self.ids[i].numpy(), self.answers[i].numpy()


def check_gradients(model, teacher):
    require(
        not teacher.training
        and all(not p.requires_grad and p.grad is None for p in teacher.parameters()),
        "mutable teacher",
    )
    totals = dict(model=0, state=0, pointer=0)
    tensors = 0
    for key, p in model.named_parameters():
        if not p.requires_grad:
            continue
        require(p.grad is not None, "unused parameter")
        square = float(torch.linalg.vector_norm(p.grad)) ** 2
        require(math.isfinite(square), "nonfinite gradient")
        totals["model"] += square
        if key.startswith("refiner."):
            totals["state"] += square
        if key.startswith("copy_head."):
            totals["pointer"] += square
        tensors += 1
    require(all(n > 0 for n in totals.values()), "unexercised state or pointer")
    return dict(tensors=tensors, norms={k: math.sqrt(v) for k, v in totals.items()})


def run(private, label):
    require(label in LABELS and torch.get_num_threads() == 1, "run one CPU thread")
    arch = catalog("17-lexical")[label]
    spec = experiment(label, arch, SUBJECT)
    name = validate_spec(spec)
    registered = private / "screen/recurrent" / (name + ".json")
    origin, release = screen_origin(label, arch)
    snapshot = private / "release" / origin
    adapter = Path(latent_train.__file__)
    require(
        read(registered) == spec
        and spec["config"]["teacher_sha256"] == TEACHER_DIGEST
        and train_module(spec) == "ops.latent_train"
        and digest(snapshot / "files.sha256") == release
        and digest(adapter) == digest(snapshot / "experiments/icml2027/ops/latent_train.py")
        and identity("research") == TRAINERS["research"],
        "release mismatch",
    )
    cfg = Recipe(**spec["config"])
    torch.manual_seed(cfg.seed)
    device = torch.device("cpu")
    with latent_train.place_basis(device), torch.device(device):
        model = cfg.build()
    teacher = load_teacher(private / spec["teacher"], cfg, model, device)
    bundle = TinyBundle(model.cfg.text_vocab)
    batch = Batch.from_rows(bundle.rows, bundle.ids.size(1))
    indices = list(range(batch.size))
    rows, linked, seeds = inputs(bundle, 0, indices, 1, device, cfg)
    targets = Targets(model.cfg, teacher, None)(bundle, indices, rows, seeds)
    require(not targets["teacher"].requires_grad, "attached teacher activations")
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        out = model(*rows, policy=tuple(cfg.policy), **targets)
        loss, chunk = combine(out, linked, batch, cfg, 1)
    require(torch.isfinite(loss) and torch.isfinite(chunk).all() and chunk[3] > 0, "bad loss")
    loss.backward()
    return dict(
        arm=name, commit=origin, release=release, recipe=digest(registered),
        teacher=TEACHER_DIGEST, adapter=digest(adapter), source=identity("research"),
        probe=digest(Path(__file__)), device="cpu", split="synthetic", steps=0,
        torch=str(torch.__version__), threads=torch.get_num_threads(),
        autocast="bf16 student, fp32 teacher", parameters=sum(p.numel() for p in model.parameters()),
        shape=list(bundle.ids.shape), **check_gradients(model, teacher),
    )


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private", required=True, type=Path)
    parser.add_argument("--label", required=True, choices=LABELS)
    parser.add_argument("--out", required=True, type=Path)
    opts = parser.parse_args()
    save(opts.out, run(opts.private, opts.label), exclusive=True)
