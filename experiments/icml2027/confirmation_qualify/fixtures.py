"""Purely generated IDs, answer metadata, teacher and tiny student."""

from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import architecture
from data import PANEL, TOKENIZER, bundle_path, check
from confirmation_schedule import plan, latent
from confirmation_schedule.runtime import OrderedBundle, inputs
from confirmation_training import runtime
from long_training import contract as c, policy
from training import config, objective
from training.targets import Targets

from . import oracle, protocol as p


class Generated:
    """Retain only metadata and generate the requested physical rows on demand."""

    def __init__(self, start):
        self.start = start
        width, b, count = plan.BUNDLES[start]
        self.path = bundle_path(Path("."), start)
        self.info = dict(tokenizer=TOKENIZER, dev=PANEL if start == 1 else None)
        self.x = SimpleNamespace(shape=(b * count, width))
        self.rows = [
            (
                dict(task="plain", answers=[])
                if j % 4
                else dict(task="span", answers=[[256, 260], [width - 32, width - 28]])
            )
            for j in range(b * count)
        ]

    def get(self, index):
        width = self.x.shape[1]
        rng = np.random.default_rng([2027, self.start, index])
        ids = rng.integers(0, 96, size=width, dtype=np.int64)
        ids[0], ids[1] = divmod(index, 96)
        answers = np.zeros(width, dtype=np.bool_)
        for lo, hi in self.rows[index]["answers"]:
            ids[lo:hi] = ids[32 : 32 + hi - lo]
            answers[lo:hi] = True
        return ids, answers


def cfg():
    return architecture.preset(
        "tiny",
        retrieval="lexical",
        supervision="none",
        copy_dim=64,
        refinement="diffusion",
        location="persistent",
        rounds=2,
        teacher_dim=32,
        latent_width=16,
    )


def teacher_cfg():
    return architecture.preset("tiny", retrieval="none", supervision="none")


class SyntheticRecipe(config.Recipe):
    def build(self):
        return architecture.build_model(cfg()).float()


def topology():
    with torch.device("meta"):
        model = architecture.build_model(cfg())
        teacher = architecture.build_model(teacher_cfg())
    return dict(
        config_sha256=c.digest(asdict(model.cfg)),
        parameters=sum(t.numel() for t in model.parameters()),
        trainable=sum(t.numel() for t in model.parameters() if t.requires_grad),
        teacher_parameters=sum(t.numel() for t in teacher.parameters()),
        width=cfg().d_model,
        vocabulary=cfg().text_vocab,
        microbatch=4,
        sequence=p.WIDTH,
        precision="bf16",
        teacher="generated",
        student="tiny-lexical-persistent",
        synthetic=True,
        production_qualification=False,
    )


def tensor_id(tensor):
    check(
        tensor.dtype in (torch.float32, torch.int64, torch.bool), "unexpected fingerprint dtype"
    )
    return sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def parameters(model):
    return torch.cat([x.detach().float().flatten() for x in model.parameters()])


def models(device):
    schedule = plan.Schedule("confirmation", 42)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(1729)
        teacher = architecture.build_model(teacher_cfg()).eval().requires_grad_(False)
    teacher_id = tensor_id(parameters(teacher))
    teacher = teacher.to(device)
    recipe = SyntheticRecipe(
        id="c-synthetic-smoke-s42",
        steps=6,
        model="research",
        seed=42,
        architecture=dict(
            retrieval="lexical",
            supervision="none",
            copy_dim=64,
            refinement="diffusion",
            location="persistent",
            rounds=2,
            latent_width=16,
            teacher_dim=32,
        ),
        policy=[2, 4096, 4],
        router_weight=0.0,
        teacher_sha256=teacher_id,
    )
    student = runtime.student(
        recipe, schedule, policy.schedule(recipe, {"mode": "stream"}), device
    )
    targets = Targets(student.cfg, teacher, None)
    return recipe, student, targets


def placement(label, step, rank, device):
    """Check native paired inputs and absolute tail counters without running a long model."""
    schedule = plan.Schedule("confirmation", label)
    start = next(i for i, _, _, count in plan.PARTS if i <= step < i + count)
    view = OrderedBundle(schedule, start, Generated(start))
    width, b = view.part.width, view.part.batch
    begin = (step - start) * b
    rows = view.rows[begin : begin + b]
    groups = objective.placements(rows, rank, p.WORLD, b == 32)
    slots, physical, mask_keys, noise_keys = [], [], [], []
    paired = reconstructed = True
    masks = sha256()
    for indices in groups:

        def arm(control):
            options = dict(family="linear") if control else {}
            recipe = config.Recipe(
                id=f"c-synthetic-s{label}",
                seed=label,
                steps=len(plan.STEPS),
                model="controls" if control else "research",
                architecture=options,
            )
            return inputs(view, begin, indices, step, device, recipe)

        (x, mask, t, w), linked, keys = arm(False)
        other, linked2, keys2 = arm(True)
        paired &= torch.equal(x, other[0]) and torch.equal(linked, linked2) and keys == keys2
        masks.update(bytes.fromhex(tensor_id(mask)))
        noise_keys.extend(keys)
        slots.extend(indices)
        physical.extend((96 * x[:, 0] + x[:, 1]).tolist())
        for k, j in enumerate(indices):
            key = schedule.row_key("corruption", step, j)
            mask_keys.append(key)
            _, answers = view.get(begin + j)
            reference = objective.corruption(
                x[k : k + 1], torch.from_numpy(answers[None]).to(device), key
            )
            reconstructed &= all(
                torch.equal(z[k : k + 1], y) for z, y in zip((mask, t, w), reference, strict=True)
            )
    offset = width * p.BLOCK_DIM // 4 - p.GROUPS
    subsequence = noise_keys[0]
    integer = latent.words([subsequence], offset, p.GROUPS, device).flatten().tolist()
    reference = oracle.words(subsequence, offset)
    noise_shape = torch.empty((1, 2, 32, p.BLOCK_DIM), dtype=torch.bfloat16, device=device)
    block = width // 32 - 2
    draws = latent.gaussian(noise_shape, [subsequence], block)
    last = latent.gaussian(noise_shape[:, :1], [subsequence], block + 1)
    tail = draws.flatten()[-len(reference) :].tolist()
    expected = [oracle.normal(x) for x in reference]
    check(len(tail) == 4 * p.GROUPS, "incomplete normal reference")
    static = dict(
        seed=label,
        step=step,
        width=width,
        start=start,
        address=runtime.address(schedule, view.part, step),
        slots=slots,
        physical=physical,
        mask_keys=mask_keys,
        latent_keys=noise_keys,
        offset=offset,
        word_sha256=oracle.word_id(integer),
    )
    return dict(
        observed=static,
        mask_sha256=masks.hexdigest(),
        paired=bool(paired),
        regenerated=bool(reconstructed),
        chunk_equal=torch.equal(draws[:, 1:], last),
        normal_error=max(abs(a - b) for a, b in zip(tail, expected, strict=True)),
        finite=bool(torch.isfinite(draws).all()),
    )
