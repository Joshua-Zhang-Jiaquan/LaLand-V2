"""Synthetic single-rank analogue of the two-stream 65K continuation replay."""

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.utils._pytree import tree_flatten

from architecture import build_model, corruption, mass_audit, preset, refinement, routing
from long_training.policy import Schedule, ScheduledModel
from training import execution
from training.objective import Batch, combine, placements
from training.train import optimizer

from .operator import same_bits
from .trial import replay


def config(arm):
    if arm == "additive":
        return preset(
            "tiny",
            encoder_layers=1,
            denoiser_layers=1,
            memory="additive",
            correction="surviving",
            retrieval="lexical",
            supervision="none",
            copy_dim=64,
            hierarchy=True,
            decoder="diffusion",
            ce_chunk=32,
        )
    if arm not in ("lexical", "indexed"):
        raise ValueError("choose a synthetic arm")
    anchor = arm == "lexical"
    return preset(
        "tiny",
        encoder_layers=1,
        denoiser_layers=1,
        memory="gated",
        correction="surviving",
        retrieval=arm,
        supervision="none" if anchor else "both",
        copy_dim=64,
        hierarchy=anchor,
        decoder="diffusion" if anchor else "ar",
        refinement="deterministic" if anchor else "diffusion",
        location="persistent",
        rounds=2,
        teacher_dim=0 if anchor else 24,
        ce_chunk=32,
    )


def snapshot(net, opt):
    return deepcopy((net.state_dict(), opt.state_dict(), torch.get_rng_state()))


def restore(build, state):
    net = build()
    opt = optimizer(net, fused=False)
    weights, moments, cpu_rng = deepcopy(state)
    net.load_state_dict(weights, strict=True)
    opt.load_state_dict(moments)
    torch.set_rng_state(cpu_rng)
    return net, opt


def gradients(net):
    result = {}
    for name, p in net.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all(), name
            result[name] = p.grad.detach().clone()
    return result


def update(net, opt, step, policy, dtype, blocks, group, segment, trace=None):
    """Model the rank-0 contribution. There is no synthetic cross-rank reduction."""
    cfg = net.cfg
    width = blocks * 32
    cuts = (width + segment - 1) // segment
    portion = [
        {"answers": [(width - 5, width - 1)] if j in (8, 9, 10, 11) else []} for j in range(16)
    ]
    batch = Batch.from_rows(portion, width)
    recipe = SimpleNamespace(
        answer_weight=0.125,
        answer_norm=True,
        router_weight=0.05,
        router_norm=True,
        state_weight=0.025,
    )
    selected, noise, mass, records = [], [], [], []
    native_select = routing.select
    native_noise = refinement.gaussian

    def observe_select(c, q, route, pos, index, diagnostics):
        chosen, ids = native_select(c, q, route, pos, index, diagnostics)
        assert ((chosen == -1) | ((chosen >= 0) & (chosen < pos[None, :, None] - 1))).all()
        assert ~((chosen[..., 0] == chosen[..., 1]) & (chosen[..., 0] >= 0)).any()
        selected.append((pos.detach().clone(), chosen.detach().clone(), ids.detach().clone()))
        return chosen, ids

    def observe_noise(x, seeds, offset):
        result = native_noise(x, seeds, offset)
        noise.append((offset, result.detach().clone()))
        return result

    opt.zero_grad(set_to_none=True)
    before = torch.get_rng_state()
    with (
        replay(policy) as trial,
        patch.object(routing, "select", observe_select),
        patch.object(refinement, "gaussian", observe_noise),
    ):
        for (row,) in placements(portion, 0, 8, False):
            seed = 47 + 64 * step + row
            gen = torch.Generator().manual_seed(seed + 6309)
            ids = torch.randint(cfg.text_vocab, (1, width), generator=gen)
            # Many earlier pages have overlapping tokens. The causal router must
            # decide which to read without seeing the contrastive labels.
            ids[:, 32::32] = ids[:, 0:1].clone()
            ids.view(-1, 32)[1:, -5:] = ids[0, :5].clone()
            answers = torch.zeros_like(ids, dtype=torch.bool)
            for a, b in portion[row]["answers"]:
                answers[:, a:b] = True
            linked = answers.any(1)
            mask, t, weight = corruption(ids, answers, seed, decoder=cfg.decoder)
            evidence = torch.full((1, blocks, 2), -1, dtype=torch.long)
            if linked.item():
                evidence[:, 2:, 0] = 0
                evidence[:, 2:, 1] = 1
            teacher = None
            if cfg.refinement == "diffusion":
                teacher = torch.randn(1, width, cfg.teacher_dim, generator=gen)
            nselect = len(selected)
            with (
                execution.section(trace, "forward"),
                mass_audit.sample(mass),
                torch.autocast(
                    "cpu",
                    dtype=torch.bfloat16,
                    cache_enabled=False,
                    enabled=dtype == torch.bfloat16,
                ),
            ):
                out = net(
                    ids,
                    mask,
                    t,
                    weight,
                    segment=segment,
                    group=group,
                    ck=True,
                    seeds=[seed],
                    teacher=teacher,
                    evidence=evidence,
                )
                loss, stats = combine(out, linked, batch, recipe, world=8)
            # Each logical forward must prepare one pair per block. Physical
            # recomputations during backward are compared separately below.
            assert len(selected) - nselect == cuts
            assert torch.equal(
                torch.cat([x[0] for x in selected[nselect:]]), torch.arange(blocks) * 2
            )
            records.append(
                (row, seed, mask, t, weight, loss.detach(), stats, len(selected), len(noise))
            )
            with execution.section(trace, "backward"):
                loss.backward()
            del out, loss
    raw = gradients(net)
    with execution.section(trace, "clip"):
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
    clipped = gradients(net)
    with execution.section(trace, "optimizer"):
        opt.step()
    assert all(p["step"].item() == step for p in opt.state.values())
    after = snapshot(net, opt)
    assert torch.equal(before, after[2])
    audit = mass_audit.summary(mass)
    assert audit["coordinates"] > 0 and audit["batches"] == 2 * cuts
    assert audit["nonfinite"] == audit["nonpositive"] == audit["flagged"] == 0
    assert len(selected) > 2 * cuts
    if cfg.refinement == "diffusion":
        assert len(noise) >= 2 * cuts
    if policy != "native":
        assert trial.seen["kv", "GroupedPages"] >= 4 * cuts
        if cfg.memory == "additive":
            assert not any(name == "history" for name, cls in trial.seen)
        else:
            assert trial.seen["history", "Factors" if policy == "joint" else "Pages"] >= 2 * cuts
    return {
        "rows": records,
        "routes": selected,
        "noise": noise,
        "mass": audit,
        "raw": raw,
        "norm": norm,
        "clipped": clipped,
        "after": after,
    }


def trace_delta(clean, traced):
    """Keep exact differences distinct from the worker replay tolerance."""
    result = {}
    for name in ("rows", "routes", "mass", "noise"):
        same_bits(clean[name], traced[name])
    same_bits(clean["after"][2], traced["after"][2])
    for name in ("raw", "norm", "clipped", "after"):
        a, spec = tree_flatten(clean[name])
        b, other = tree_flatten(traced[name])
        assert spec == other
        changes = 0
        worst = 0.0
        fraction = 0.0
        for x, y in zip(a, b, strict=True):
            if not torch.is_tensor(x) or not x.is_floating_point():
                same_bits(x, y)
                continue
            assert x.dtype == y.dtype and x.shape == y.shape
            assert torch.isfinite(x).all() and torch.isfinite(y).all()
            left, right = [v.contiguous().reshape(-1).view(torch.uint8) for v in (x, y)]
            if torch.equal(left, right):
                continue
            changes += int((left != right).sum())
            difference = (x.double() - y.double()).abs()
            worst = max(worst, float(difference.max()))
            fraction = max(fraction, float((difference / (1e-5 + 0.002 * x.double().abs())).max()))
        assert fraction <= 1
        if changes:
            result[name] = dict(
                bytes_different=changes, max_abs=worst, relative_to_tolerance=fraction
            )
    return result


def qualify(arm="lexical", dtype=torch.bfloat16, blocks=6, group=2, segment=32, fixed=False):
    if segment <= 0 or segment % 32 or group < 1 or blocks * 32 <= segment * group:
        raise ValueError("exercise nested outer and inner checkpoint replay")
    if dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("FP32 or BF16 required")
    cfg = config(arm)

    def build():
        if fixed:
            # Exercise the original ScheduledModel cut replay at toy sizes.
            # No worker or launch plan is built by this shape-only fixture.
            plan = Schedule("segment", segment, cfg.ce_chunk)
            return ScheduledModel(cfg, {blocks * 32: plan})
        return build_model(cfg)

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(478)
        net = build()
        opt = optimizer(net, fused=False)
        # Begin from a real optimizer update. Test a restored next update and
        # require the same bits as uninterrupted native execution.
        start = update(net, opt, 1, "native", dtype, blocks, group, segment)["after"]
        ref = update(net, opt, 2, "native", dtype, blocks, group, segment)
        counts = {}
        for policy in ("native", "kv", "joint"):
            actual = update(*restore(build, start), 2, policy, dtype, blocks, group, segment)
            counts[policy] = same_bits(ref, actual)
        # Compare the traced candidate to an independently traced native
        # reference. Report any trace-vs-clean rounding for both methods.
        delta = {}
        for policy in ("native", "joint"):
            observer = execution.Trace(torch.device("cpu"))
            actual = update(
                *restore(build, start), 2, policy, dtype, blocks, group, segment, observer
            )
            assert observer.ops["forward"] and observer.ops["backward"]
            delta[policy] = trace_delta(ref, actual)
            if policy == "native":
                traced_native = actual
            else:
                counts["traced_joint_against_traced_native"] = same_bits(traced_native, actual)
        assert delta["native"] == delta["joint"]
        return dict(
            arm=arm,
            segment=segment,
            memory=cfg.memory,
            supervision=cfg.supervision,
            retrieval=cfg.retrieval,
            refinement=cfg.refinement,
            hierarchy=cfg.hierarchy,
            decoder=cfg.decoder,
            dtype=str(dtype),
            blocks=blocks,
            replay_mode="fixed segment" if fixed else "nested stream",
            group=None if fixed else group,
            checked_elements=counts,
            raw_parameter_tensors=len(ref["raw"]),
            coordinates=ref["mass"]["coordinates"],
            selects_including_recompute=len(ref["routes"]),
            gaussian_calls=len(ref["noise"]),
            norm=float(ref["norm"]),
            clean_restore_exact=True,
            traced_pair_exact=True,
            trace_vs_clean_exact=not delta["native"],
            trace_vs_clean_nonzero=delta,
        )
