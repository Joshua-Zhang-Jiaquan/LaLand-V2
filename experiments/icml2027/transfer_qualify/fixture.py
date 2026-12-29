"""Deterministic synthetic clean rows and a generated teacher with the intended shape."""

from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from confirmation_schedule import plan
from confirmation_schedule.runtime import OrderedBundle
from confirmation_training import runtime
from data import PANEL, TOKENIZER, bundle_path, check
from long_training import contract as c
from model import LaLaLanD, pilot
from training.targets import Targets
from transfer_readiness import capacity

WIDTH = 16384
BATCH = 32
STEPS = 120
VOCAB = 248070
TEACHER_SEED = 13370271
VERSION = "transfer-generated-v1"


class Generated:
    """Keep one screen-shaped metadata table. Each get constructs one clean row."""

    def __init__(self, width=WIDTH, vocabulary=VOCAB):
        check(width >= 128 and width % 32 == 0 and vocabulary > 16, "unaligned generated shape")
        self.path = bundle_path(Path("."), 1)
        self.info = dict(tokenizer=TOKENIZER, dev=PANEL)
        width0, batch, count = plan.BUNDLES[1]
        check(width0 == WIDTH and batch == BATCH and count >= STEPS, "changed initial bundle")
        self.x = SimpleNamespace(shape=(batch * count, width))
        self.vocabulary = vocabulary
        self.rows = [self.metadata(index, width) for index in range(batch * count)]

    @staticmethod
    def metadata(index, width):
        if index % 4:
            return dict(task="plain", answers=[])
        links = []
        groups = min(16, width // 128)
        for j in range(1, groups + 1):
            a = ((j * width // groups) // 32 - 1) * 32
            links.append(dict(answer=[a, a + 4], evidence=[a - 96], query_start=a - 8))
        return dict(task="span", answers=[x["answer"] for x in links], annotations=links)

    def get(self, index):
        check(type(index) is int and 0 <= index < len(self.rows), "invalid physical row")
        width = self.x.shape[1]
        rng = np.random.Generator(np.random.PCG64([2027, 45, 1, index]))
        x = rng.integers(0, self.vocabulary, size=width, dtype=np.int64)
        a = np.zeros(width, dtype=np.bool_)
        for link in self.rows[index].get("annotations", ()):
            p = link["evidence"][0]
            left, right = link["answer"]
            x[left - 8 : left] = x[p : p + 8]
            x[left:right] = x[p + 8 : p + 12]
            a[left:right] = True
        return x, a


def bundle():
    return OrderedBundle(capacity.SCHEDULE, 1, Generated())


@lru_cache(maxsize=1)
def addresses():
    seq = tuple(runtime.history(capacity.SCHEDULE, STEPS))
    check(len(seq) == len(set(seq)) == STEPS and all(c.is_hash(v) for v in seq), "schedule address")
    return seq


def hash_rows(view, steps):
    """Hash effective ordered bytes, metadata and RNG intervals in one small pass."""
    check(0 < steps <= STEPS, "unexpected trajectory length")
    h = sha256(
        c.canonical(
            dict(
                protocol=VERSION,
                width=WIDTH,
                batch=BATCH,
                vocabulary=VOCAB,
                steps=steps,
                addresses=addresses()[:steps],
                integers="little-endian int64",
                answer_mask="uint8",
            )
        )
    )
    for j in range(steps * BATCH):
        x, a = view.get(j)
        h.update(c.canonical([view.part.indices[j], view.rows[j]]))
        h.update(x.astype("<i8", copy=False).tobytes())
        h.update(a.astype(np.uint8, copy=False).tobytes())
    return h.hexdigest()


@lru_cache(maxsize=1)
def identity():
    return hash_rows(bundle(), STEPS)


class SyntheticTargets(Targets):
    """Use the native Targets call without opening the screen annotation manifest."""

    def __init__(self, cfg, teacher):
        self.teacher = teacher
        self.labels = cfg.supervision in ("both", "evidence")
        self.tags = {}
        check((cfg.refinement == "diffusion") == (teacher is not None), "wrong generated teacher")
        if teacher is not None:
            check(
                not teacher.training
                and all(not x.requires_grad for x in teacher.parameters())
                and teacher.cfg.d_model == (cfg.teacher_dim or cfg.d_model)
                and teacher.cfg.text_vocab == cfg.text_vocab
                and teacher.cfg.mask_id == cfg.mask_id,
                "synthetic teacher dimensions",
            )


def generated_teacher(device, cfg=None):
    """A random legacy teacher. Never accept a tensor, filename or external weight source."""
    check(device.type in ("cpu", "cuda"), "unexpected teacher device")
    with torch.random.fork_rng(devices=[] if device.type == "cpu" else [device.index]):
        torch.random.default_generator.manual_seed(TEACHER_SEED)
        if device.type == "cuda":
            torch.cuda.default_generators[device.index].manual_seed(TEACHER_SEED)
        with torch.device(device):
            return LaLaLanD(cfg or pilot(True)).float().eval().requires_grad_(False)
