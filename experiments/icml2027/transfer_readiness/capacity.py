"""Count the actual model on meta, with no real weights, input tokens or checkpoints."""

from dataclasses import asdict
from functools import lru_cache

import torch

from analysis_dev import screens
from campaign import matrix
from confirmation import contract, stages
from confirmation_training.gates import Stage
from confirmation_schedule import plan
from data import check
from evaluation import controls, development
from evaluation.long_context import digest
from finalist_dev.reports import variant
from long_training import policy
from model import LaLaLanD, pilot
from training import config

ANCHOR = "17-lexical"
SCHEDULE = plan.Schedule("transfer", 45)
GIB = 1 << 30
BOARD = 80 * GIB


def recipes(label):
    """Derive both identities. No run spec leaves this module."""
    choices = matrix.catalog(ANCHOR)
    check(label in choices and screens.SUBJECT == "a1r1-w5", "unknown catalog or objective")
    result = []
    for phase, size, seed in (("confirmation", "200m", 42), ("transfer", "1b", 45)):
        spec = matrix.experiment(
            label, choices[label], screens.SUBJECT, phase=phase, size=size, seed=seed
        )
        recipe = config.Recipe(**spec["config"])
        check(recipe.steps == 11778, "wrong training horizon")
        result.append(recipe)
    small, large = result
    expected = small.fixed()
    expected["architecture"]["size"] = "1b"
    if small.teacher_sha256 is not None:
        expected["architecture"]["teacher_dim"] = 640
        check(small.teacher_sha256 == matrix.TEACHER_DIGEST, "wrong teacher")
    check(
        variant(expected) == variant(large.fixed())
        and SCHEDULE.accepts(large)
        and large.policy == [1, 1024, 60]
        and large.pin_steps == [128, 512]
        and large.pin_hours == [1.0]
        and large.stream == {},
        "transfer changed an objective, teacher, topology or execution default",
    )
    return small, large


def accounting(model):
    """FP32 AdamW after every trainable tensor receives a gradient, per DDP replica."""
    params = list(model.parameters())
    check(
        params and all(p.dtype == torch.float32 for p in params),
        "expected FP32 parameters under BF16 autocast",
    )
    trainable = [p for p in params if p.requires_grad]
    count = sum(p.numel() for p in params)
    trained = sum(p.numel() for p in trainable)
    decay = sum(p.numel() for p in trainable if p.ndim >= 2)
    check(trained > 0, "no trainable parameters")
    weights = 4 * count
    gradients = 4 * trained
    moments = 2 * gradients
    steps = 4 * len(trainable)
    buffers = sum(t.numel() * t.element_size() for t in model.buffers())
    # Use object identity for tied modules and persistent buffers.
    values = {id(t): t for t in model.state_dict(keep_vars=True).values()}
    persistent = sum(t.numel() * t.element_size() for t in values.values()) - weights
    check(0 <= persistent <= buffers, "unexpected model payload")
    return dict(
        parameters=count,
        frozen=count - trained,
        trainable=trained,
        decay=decay,
        no_decay=trained - decay,
        trainable_tensors=len(trainable),
        weights_bytes=weights,
        buffers_bytes=buffers,
        persistent_buffers_bytes=persistent,
        gradients_bytes=gradients,
        adamw_moments_bytes=moments,
        adamw_steps_bytes=steps,
        optimizer_bytes=moments + steps,
        checkpoint_tensor_bytes=weights + persistent + moments + steps,
        with_gradients_bytes=weights + gradients + buffers + moments + steps,
    )


@lru_cache(maxsize=1)
def _teacher_bytes():
    with torch.device("meta"):
        m = LaLaLanD(pilot(True)).float()
    check(
        sum(p.numel() for p in m.parameters()) == 199635840 and m.cfg.d_model == 640,
        "changed legacy teacher shape",
    )
    return sum(t.numel() * t.element_size() for t in (*m.parameters(), *m.buffers()))


def model_spec(model, recipe, count):
    cfg = model.cfg
    metric = (
        controls._metric(cfg.family)
        if recipe.model == "controls"
        else development._region_metric(model)
    )
    return dict(
        source=config.identity(recipe.model),
        parameters=count,
        rounds=recipe.architecture.get("rounds", 1),
        decoder=cfg.decoder,
        region_metric=metric,
    )


def kv_floor(cfg):
    """BF16 K/V payload only at the end of a complete 524K prefill, excluding all other states."""
    family = getattr(cfg, "family", "research")
    tokens, banks = 524288, 1
    if family != "research":
        banks = cfg.layers
        if family == "window":
            tokens = cfg.window - 1
        elif family == "linear":
            tokens = 0
        else:
            check(family in ("dense", "sparse", "hybrid"), "unknown control cache")
    kv = 2 * 2 * cfg.kv_heads * cfg.dh * tokens * banks
    return {"batch1_bytes": kv, "batch8_bytes": 8 * kv, "batch8_exceeds_80_gib": 8 * kv > BOARD}


def arm(label):
    small, large = recipes(label)
    stream = policy.schedule(large, {"mode": "stream"})
    with torch.device("meta"):
        model = policy.build(large, stream)
    check(
        all(p.device.type == "meta" for p in (*model.parameters(), *model.buffers())),
        "unexpected parameter or buffer allocation",
    )
    cfg = model.cfg
    check(
        (cfg.d_model, cfg.n_heads, cfg.kv_heads, cfg.embed_width, cfg.max_seq)
        == (1536, 24, 4, 512, 524288)
        and (
            (cfg.layers, cfg.ffn) == (36, 4128)
            if large.model == "controls"
            else (cfg.encoder_layers, cfg.denoiser_layers, cfg.ffn, cfg.body_ffn)
            == (20, 16, 4096, 4096)
        ),
        "unexpected transfer dimensions",
    )
    teacher = _teacher_bytes() if large.teacher_sha256 else 0
    memory = accounting(model)
    # If the present DDP checkpoint policy is retained, each pin and every 128th
    # update writes the complete state once. Subsequent pruning only affects retention.
    pins = {*large.pin_steps, *(i for cap in stages.CAPS for i in Stage(cap).pins)}
    writes = pins.union(range(128, large.steps + 1, 128))
    memory.update(
        fixed_pins=len(pins),
        minimum_writes=len(writes),
        minimum_pinned_bytes=len(pins) * memory["checkpoint_tensor_bytes"],
        minimum_written_bytes=len(writes) * memory["checkpoint_tensor_bytes"],
        frozen_teacher_bytes=teacher,
        per_replica_static_bytes=memory["with_gradients_bytes"] + teacher,
    )
    return dict(
        label=label,
        confirmation_variant=variant(small.fixed()),
        transfer_variant=variant(large.fixed()),
        model=model_spec(model, large, memory["parameters"]),
        config_sha256=digest(asdict(cfg)),
        run_id=large.id,
        teacher=large.teacher_sha256,
        memory=memory,
        prefill_kv_floor=kv_floor(cfg),
    )


def pair(arms):
    check(set(arms) == set(contract.ROLES), "two roles required")
    a, b = (arms[r]["model"] for r in contract.ROLES)
    check(
        a["rounds"] >= 2 and a["region_metric"] != "unavailable" and b["rounds"] == 1,
        "expected routed loop versus single pass",
    )
    lo, hi = sorted([a["parameters"], b["parameters"]])
    return dict(
        relative_parameter_gap=(hi - lo) / lo,
        parameter_gate=50 * (hi - lo) <= lo,
        batch8_kv_impossible_on_80_gib=[
            r for r in contract.ROLES if arms[r]["prefill_kv_floor"]["batch8_exceeds_80_gib"]
        ],
    )
