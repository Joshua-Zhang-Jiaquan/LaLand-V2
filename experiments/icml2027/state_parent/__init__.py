"""Independent, pre-plan CPU witness for one registered predictive-state parent."""

from contextlib import contextmanager
from dataclasses import asdict
from hashlib import sha256
import math
import mmap
import os
from pathlib import Path
from types import SimpleNamespace

import torch

from campaign.matrix import TEACHER
from cycle_four import replay
from state_controller.checkpoints import name
from state_loop import recipe
import state_measure as m
from state_observe import fingerprints, teacher_hash
from state_storage import files
from state_storage.validate import parent_receipt, validate
from state_trace import _parse
from state_trial import _optimizer
from stream_update.state import fingerprint
from training import config, train
from vocab_qualify.protocol import check, pin

__all__ = ["witness"]


def _inventory(releases):
    names = [name(p) for p, *_ in train.bundles()]
    check(
        set(releases) == set(names)
        and all(pin(v) for v in releases.values())
        and sha256("".join(releases[k] for k in names).encode()).hexdigest() == config.INVENTORY,
        "wrong release inventory",
    )
    return {k: releases[k] for k in names}


@contextmanager
def _pair(path, key):
    """Hold both files across native reads. Require the private single-writer staging contract."""
    root, names = path.parent, files._names(path.name)
    with files._open_dir(root, files._folder(root), set(names)) as fd:
        with files._file(fd, names[0]) as payload, files._file(fd, names[1]) as side:
            raw = side.read(files._LIMIT + 1)
            check(len(raw) <= files._LIMIT, "oversized receipt")
            meta = _parse(raw)
            check(meta.pop("sha256") == key, "different checkpoint key")
            yield meta, raw, payload
            check(set(os.listdir(fd)) == set(names), "changed staged files")


def _lineage(c, cfg, parent, p, identity_pin, review, review_pin, context):
    step = c["start"]
    check(
        pin(identity_pin)
        and m.digest(p) == identity_pin
        and pin(review_pin)
        and m.digest(review) == review_pin
        and m.digest(context) == review["context"]
        and set(context)
        == {"commit", "release", "source", "prior", "billing", "teacher", "teacher_sidecar"}
        and all(pin(x) for x in context.values())
        and context["teacher"] == c["teacher"] == cfg.teacher_sha256
        and context["teacher_sidecar"] == c["teacher_receipt"],
        "unwitnessed parent, review, context or teacher",
    )
    key = p["sha256"]
    check(
        pin(key)
        and pin(p["metadata"])
        and parent.name == f"step-{step:06d}.pt"
        and m._same(
            p,
            dict(
                arm=c["arm"],
                step=step,
                positions=replay.TOKENS[step],
                seed=42,
                sha256=key,
                release_sha256=context["release"],
                source=context["source"],
                recipe=m.digest(cfg.fixed()),
                teacher=c["teacher"],
                metadata=p["metadata"],
            ),
        )
        and review["cursor"] == m.digest(dict(file=parent.name, step=step, sha256=key)),
        "wrong training parent",
    )
    hours = review["update_hours"], review["scheduler_hours"]
    check(
        review["passed"] is True
        and review["status"] == "complete"
        and review["id"] == cfg.id
        and review["arm"] == c["arm"]
        and m._same([review["step"], review["positions"]], [step, p["positions"]])
        and type(review["attempts"]) is int
        and 1 <= review["attempts"] < 1000
        and all(pin(review[k]) for k in ("archive", "profile", "score", "canonical", "evidence"))
        and m._same(review["gates"]["steps"], [k for k in (128, *config.ENDS) if k <= step])
        and pin(review["gates"]["chain"])
        and all(type(v) in (int, float) for v in hours)
        and 0 < hours[0] <= hours[1] < math.inf,
        "incomplete training review",
    )
    return hours


def _basis(student, c):
    # iterative.reader.Reader constructs this CPU buffer before the device transfer.
    gen = torch.Generator(device="cpu").manual_seed(7489)
    expected = torch.nn.functional.normalize(
        torch.randn(c["d_model"], c["latent"], generator=gen, dtype=torch.float32, device="cpu"),
        dim=0,
    )
    key = "refiner.target_basis"
    saved = student.state_dict()
    actual = {k: v for k, v in student.named_buffers() if k not in saved}
    basis = fingerprint({key: expected})
    check(
        set(actual) == {key}
        and not actual[key].requires_grad
        and actual[key].device.type == "cpu"
        and fingerprint(actual) == basis,
        "changed nonpersistent basis",
    )
    return basis


def _teacher(path, student, cfg, c):
    registered = Path(TEACHER)
    check(path.name == registered.name, "wrong teacher filename")
    with _pair(path, c["teacher"]) as (meta, raw, _):
        check(
            sha256(raw).hexdigest() == c["teacher_receipt"]
            and meta["recipe"]["id"] == registered.parent.name
            and (meta["step"], meta["seed"], meta["world"]) == (128, 42, m.WORLD),
            "wrong teacher receipt",
        )
        teacher = train.load_teacher(path, cfg, student, torch.device("cpu"))
        check(
            sum(p.numel() for p in teacher.parameters()) == c["teacher_params"]
            and all(t.device.type == "cpu" for t in teacher.state_dict().values()),
            "wrong teacher inventory",
        )
        return teacher_hash(teacher)


@torch.no_grad()
def witness(
    parent,
    teacher,
    *,
    arm,
    width,
    releases,
    parent_identity,
    identity_pin,
    review,
    review_pin,
    context,
):
    """Return private initial state and the student-specific portion of the worker identity."""
    check(type(width) is int and type(arm) is str, "expected a registered width and arm")
    c = m.spec(arm, width)
    cfg = recipe.Recipe(**recipe.design(arm, c["start"] + 120))
    parent, teacher = Path(parent), Path(teacher)
    check(
        not parent.parent.is_relative_to(teacher.parent)
        and not teacher.parent.is_relative_to(parent.parent)
        and torch.serialization.get_default_mmap_options() == mmap.MAP_PRIVATE
        and torch.get_default_dtype() == torch.float32,
        "isolated private copies and FP32 required",
    )
    p = parent_identity
    hours = _lineage(c, cfg, parent, p, identity_pin, review, review_pin, context)
    source = SimpleNamespace(
        files=SimpleNamespace(source=parent.parent),
        hours=hours,
        releases=_inventory(releases),
        parent=p,
    )
    with _pair(parent, p["sha256"]) as (meta, raw, stream):
        check(
            raw == files._json(meta, p["sha256"]) and m.digest(meta) == p["metadata"],
            "wrong training sidecar",
        )
        parent_receipt(source, meta)
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            student = cfg.build()
            check(
                student.training
                and m._same(asdict(student.cfg), meta["config"])
                and sum(p.numel() for p in student.parameters()) == c["params"]
                and sum(p.numel() for p in student.parameters() if p.requires_grad)
                == c["trainable"]
                and all(
                    p.device.type == "cpu" and p.dtype == torch.float32
                    for p in student.parameters()
                ),
                "wrong student inventory",
            )
            basis = _basis(student, c)
            frozen = _teacher(teacher, student, cfg, c)
        opt = train.optimizer(student, True)
        restored = replay.checked_restore(parent, student, opt, meta, p["sha256"])
        check(m._same(meta, restored) and _basis(student, c) == basis, "parent changed")
        _optimizer(student, opt)
        opt.zero_grad(set_to_none=True)
        initial, _ = fingerprints(student, opt, c["start"], gradients=False)

        # Reconcile with raw tensor dtypes and fresh group settings. AdamW loading can
        # convert tensors to the parameter dtype and adopt the serialized hyperparameters.
        payload = torch.load(
            f"/proc/self/fd/{stream.fileno()}", weights_only=True, map_location="cpu", mmap=True
        )
        check(
            type(payload) is dict
            and set(payload) == {"model", "optimizer", "meta"}
            and m._same(payload["meta"], meta),
            "wrong parent payload",
        )
        validate(payload, student, train.optimizer(student, True), cfg, initial)
    return dict(
        initial=initial,
        identity=dict(
            spec=c,
            config=m.digest(meta["config"]),
            recipe=p["recipe"],
            checkpoint=p["sha256"],
            teacher_state=frozen,
            review=review_pin,
        ),
        target_basis_sha256=basis,
        parent_identity_sha256=identity_pin,
    )
