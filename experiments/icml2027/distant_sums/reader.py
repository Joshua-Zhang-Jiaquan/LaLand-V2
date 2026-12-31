"""Offline matched forward passes. The generation code never receives the labels."""

from dataclasses import asdict
from pathlib import Path

import torch
from torch.nn import functional as F

from data import read, sha
from .custody import validate
from .panel import DIGITS, check, fingerprint

MODES = {
    "live": {},
    "feedback_off": {"no_feedback": True},
    "copy_off": {"no_copy": True},
    "linear_off": {"no_linear": True},
    "sparse_off": {"no_sparse": True, "no_copy": True},
    "memory_off": {"no_memory": True},
}


def load(path, expected, span):
    path = Path(path)
    sidecar = path.with_suffix(".json")
    check(
        sidecar.is_file() and not sidecar.is_symlink(), "missing or redirected sidecar"
    )
    record = read(sidecar)
    check(path.is_file() and not path.is_symlink(), "missing or redirected checkpoint")
    check(
        len(expected) == 64 and record.pop("sha256") == expected == sha(path),
        "payload digest",
    )
    role = record["recipe"]["arm"]
    cycle = record["recipe"]["cycle"]
    step = record["step"]
    check(
        record["world"] == 8 and not record.get("blocked"),
        "blocked checkpoint or world",
    )
    identity = dict(
        arm=role,
        cycle=cycle,
        step=step,
        checkpoint=expected,
        seed=record["seed"],
        source=record["source"],
        release=record["release_sha256"],
        positions=record["tokens"],
    )
    validate(identity, expected, span)
    if cycle == 4:
        from cycle_four import campaign

        recipe = campaign.Recipe(**campaign.design(role))
    else:
        check(cycle == 3, "unrecognized reader")
        from cycle_three import campaign

        recipe = campaign.Recipe(**campaign.design(role, step))
    check(
        fingerprint(recipe.fixed()) == fingerprint(record["recipe"]),
        "wrong architecture",
    )
    payload = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    check(payload["meta"] == record, "payload sidecar")
    with torch.device("meta"):
        model = recipe.build()
    model.load_state_dict(payload["model"], strict=True, assign=True)
    check(
        fingerprint(asdict(model.cfg)) == fingerprint(record["config"])
        and all(p.device.type == "cpu" for p in model.parameters()),
        "reader config or device",
    )
    return model.eval(), identity


def decode(model, state, mode):
    """Greedy AR, three slots. Recompute every mode from the same clean prefix."""
    check(
        mode in MODES and not model.training and model.cfg.decoder == "ar",
        "reader mode",
    )
    opts = dict(MODES[mode])
    y = torch.full(
        (1, 1, 32), model.cfg.mask_id, device=model.bos.device, dtype=torch.long
    )
    rot = model.rotation(y, state.keys.size(1) * 16)
    plan, bank, pages, _, _ = model.prepare(
        y, rot, False, False, state, diagnostics=opts, seeds=42, read_only=True
    )
    first = None
    t = y.new_ones((1, 1))
    for i in range(3):
        h, _, mass = model.denoise(y, t, rot, plan, bank)
        scores = model.score_slots(h, bank, (slice(None), 0, i))
        check(
            scores.shape == (1, model.cfg.text_vocab)
            and torch.isfinite(scores).all()
            and torch.isfinite(mass).all(),
            "invalid logits",
        )
        if i == 0:
            # Expose all ten digit scores to the grader. No candidate IDs
            # influence the model's logits or unconstrained generation.
            first = F.log_softmax(scores.float(), dim=-1)[0, list(DIGITS)].tolist()
        y[0, 0, i] = scores.argmax(-1)[0]
    return dict(
        pages=pages[0, 0].tolist(), digits=first, generated=y[0, 0, :3].tolist()
    )


@torch.inference_mode()
def read_family(model, prefixes):
    check(
        prefixes.shape[0] == 4 and model.bos.device.type == "cpu",
        "expected four CPU prompts",
    )
    records = []
    with torch.autocast("cpu", dtype=torch.bfloat16):
        for row in prefixes:
            prefix = torch.tensor(row.astype("int64"), dtype=torch.long).unsqueeze(0)
            state = model.commit(prefix)
            records.append({mode: decode(model, state, mode) for mode in MODES})
            del state
    return records
