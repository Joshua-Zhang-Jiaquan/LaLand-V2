"""Verify external parent evidence and the complete mapped student before applying it."""

from copy import deepcopy
from hashlib import sha256
from itertools import chain
import math
from types import SimpleNamespace

import torch

from confirmation_training.binding import bind
from cycle_four import replay
import state_measure as m
from state_controller import _schedule, checkpoints as cp
from state_observe.commitments import _model_hash
from state_score import checkpoint
from state_trial import _optimizer
from stream_update.state import fingerprint
from training import config, train
from vocab_qualify.protocol import check, pin

INVENTORY = config.INVENTORY


def evidence(t, parent, plan_pin, review, context, identity, identity_pin):
    """Check the supplied private host review and original state_score identity."""
    c = t.spec
    step = c["start"]
    expected = cp.parent(t)
    names = [cp.name(p) for p, *_ in train.bundles()]
    check(
        pin(plan_pin)
        and _schedule(t) == plan_pin
        and pin(identity_pin)
        and m.digest(identity) == identity_pin
        and set(t.releases) == set(names)
        and all(pin(v) for v in t.releases.values())
        and sha256("".join(t.releases[k] for k in names).encode()).hexdigest() == INVENTORY,
        "unwitnessed plan, parent identity or release inventory",
    )
    check(
        m.digest(review) == t.identity["review"]
        and m.digest(context) == review["context"]
        and set(context)
        == {"commit", "release", "source", "prior", "billing", "teacher", "teacher_sidecar"}
        and all(pin(v) for v in context.values())
        and context["teacher"] == c["teacher"] == t.recipe.teacher_sha256
        and context["teacher_sidecar"] == c["teacher_receipt"]
        and review["status"] == "complete"
        and review["passed"] is True
        and review["id"] == t.recipe.id
        and review["arm"] == c["arm"]
        and type(review["step"]) is int
        and review["step"] == step
        and type(review["positions"]) is int
        and review["positions"] == expected["tokens"]
        and type(review["attempts"]) is int
        and 1 <= review["attempts"] < 1000
        and all(pin(review[k]) for k in ("archive", "profile", "score", "canonical", "evidence"))
        and m._same(review["gates"]["steps"], [k for k in (128, *config.ENDS) if k <= step])
        and pin(review["gates"]["chain"])
        and all(type(review[k]) in (float, int) for k in ("update_hours", "scheduler_hours"))
        and 0 < review["update_hours"] <= review["scheduler_hours"] < math.inf,
        "unverified parent history, teacher or stage gates",
    )
    key = t.identity["checkpoint"]
    check(
        parent.name == f"step-{step:06d}.pt"
        and review["cursor"] == m.digest(dict(file=parent.name, step=step, sha256=key))
        and pin(identity["metadata"])
        and m._same(
            identity,
            dict(
                arm=c["arm"],
                step=step,
                positions=expected["tokens"],
                seed=42,
                sha256=key,
                source=context["source"],
                release_sha256=context["release"],
                recipe=m.digest(expected["recipe"]),
                teacher=c["teacher"],
                metadata=identity["metadata"],
            ),
        )
        and identity["recipe"] == t.identity["recipe"]
        and m.digest(expected["config"]) == t.identity["config"],
        "different parent checkpoint, recipe or cursor",
    )
    return expected


def parent_receipt(session, meta):
    # Reuse the original checker. Its sole data lookup is replaced by the already
    # authenticated release map held by the controller. bundle_path only forms names.
    cfg = SimpleNamespace(
        releases=lambda _: session.releases,
        INVENTORY=config.INVENTORY,
        LONG_DEV=config.LONG_DEV,
        STARTS=config.STARTS,
        STEPS=config.STEPS,
    )
    original = bind(checkpoint._receipt, config=cfg)
    p = session.parent
    original(session.files.source, meta, p["arm"], p["step"], p["release_sha256"])
    check(
        meta["source"] == p["source"]
        and session.hours[0] <= meta["hours"] <= session.hours[1]
        and all(
            item["values"] == m.SAMPLE_VALUES
            for stage in meta["replays"].values()
            for item in stage["checks"]
        ),
        "inconsistent training clock or replay",
    )


def _key(t):
    return t.device, t.untyped_storage().data_ptr()


def isolate(student, opt, teacher):
    """Keep the teacher and DDP gradient buckets out of the checkpoint."""
    _optimizer(student, opt)
    forbidden = {_key(v) for v in chain(teacher.parameters(), teacher.buffers())}
    forbidden.update(_key(p.grad) for p in student.parameters() if p.grad is not None)
    weights = student.state_dict()
    entries = opt.state_dict()
    # Registered state dictionaries have only plain version metadata and Adam
    # group settings. Reject opaque payloads hidden in these non-tensor fields.
    check(
        set(entries) == {"param_groups", "state"}
        and set(vars(weights)) <= {"_metadata"}
        and all(set(s) == {"step", "exp_avg", "exp_avg_sq"} for s in entries["state"].values()),
        "unregistered optimizer or module state",
    )
    m.digest([vars(weights), entries["param_groups"]])
    for v in chain(weights.values(), *(s.values() for s in entries["state"].values())):
        check(
            type(v) is torch.Tensor
            and not v.requires_grad
            and _key(v) not in forbidden
            and v.is_contiguous()
            and v.untyped_storage().nbytes() == v.nbytes,
            "foreign or shared student storage",
        )
    return weights, entries


def validate(payload, student, opt, recipe, state):
    """Match typed raw tensors to the witnessed state, including nonpersistent buffers."""
    step = payload["meta"]["step"]
    weights, adam = payload["model"], payload["optimizer"]
    reference = student.state_dict()
    check(
        set(weights) == set(reference)
        and set(adam) == {"state", "param_groups"}
        and all(type(k) is int for k in adam["state"])
        and all(
            t.dtype == reference[k].dtype and t.shape == reference[k].shape
            for k, t in weights.items()
        ),
        "wrong student or optimizer inventory",
    )
    for t in chain(weights.values(), *(s.values() for s in adam["state"].values())):
        check(
            type(t) is torch.Tensor
            and not t.requires_grad
            and t.device.type == "cpu"
            and t.is_contiguous()
            and t.untyped_storage().nbytes() == t.nbytes,
            "unexpected checkpoint storage",
        )
    checkpoint._counters(student, adam, step)
    names = {p: k for k, p in student.named_parameters() if p.requires_grad}
    groups = deepcopy(opt.state_dict()["param_groups"])
    settings = []
    moments = {}
    for g, live in zip(groups, opt.param_groups, strict=True):
        g["lr"] = recipe.lr(step, replay.TOKENS[step])
        keys = [names[p] for p in live["params"]]
        settings.append(dict(members=keys, settings={k: v for k, v in g.items() if k != "params"}))
        for key, i in zip(keys, g["params"], strict=True):
            entry = adam["state"][i]
            check(
                entry["step"].shape == ()
                and entry["step"].dtype == torch.float32
                and all(
                    (chunk >= 0).all() for chunk in entry["exp_avg_sq"].flatten().split(1 << 20)
                ),
                "invalid AdamW step or variance",
            )
            for field, value in entry.items():
                moments[key + "." + field] = value
    check(
        m._same(adam["param_groups"], groups)
        and adam["param_groups"] == groups
        and m._same(
            dict(
                step=step,
                parameter_tensors=len(names),
                model=_model_hash(student, fingerprint(weights)),
                groups=m.digest(settings),
                moments=fingerprint(moments),
                gradients=None,
            ),
            dict(state, gradients=None),
        ),
        "checkpoint state differs from the recorded update",
    )
