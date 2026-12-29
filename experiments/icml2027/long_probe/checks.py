"""Small, synthetic numerical and causal probes. No optimization or weight updates."""

import math
from unittest.mock import patch

import torch
from torch.nn import functional as F

import architecture
import model
from architecture import archive, memory
from controls import attention
from long_audit.dense_bias import bias_only
from numerics.exclusion import feature, replay, workload
from training.execution import Trace

from .kv import difference, mismatches


def _max(x):
    value = float(x.detach().abs().max())
    if not math.isfinite(value):
        raise FloatingPointError("nonfinite diagnostic")
    return value


def _relative(x, ref):
    return _max((x.double() - ref.double()).norm() / ref.double().norm().clamp_min(1e-24))


def correction(kind, seed, device):
    """Compare the live surviving-write correction to independent positive replay."""
    additive = kind == "additive"
    p, selected, *cpu = workload("initial" if additive else kind, seed)
    k, v, q, f, w, local_k, local_v = (t.to(device) for t in cpu)
    # Reproduce BF16 input quantization. Differentiate FP32 coordinates on both
    # paths to keep gradient rounding from obscuring subtraction error.
    k = k.float().requires_grad_(True)
    v = v.float().requires_grad_(True)
    if additive:
        f, w = torch.ones_like(f), torch.ones_like(w)
    pos = torch.arange(0, p + 2, 2, device=device)
    chosen = torch.stack(((pos - 2).clamp_min(-1), (pos - 3).clamp_min(-1)), -1)[None]
    chosen[0, -1] = torch.tensor(selected, device=device)
    scan = memory.scan(model.state_of(k, v), None if additive else f, None if additive else w)
    state, rk, rv, ok, count = memory.partition(
        scan, pos, chosen, archive.Pages((k,)), archive.Pages((v,)), "surviving"
    )
    state = state[:, -1:]
    ref = replay(k, v, f, w, p, selected, torch.float64)
    probe = torch.ones_like(state) / state.numel()
    calculated = torch.autograd.grad(state, (k, v), grad_outputs=probe)
    truth_grad = torch.autograd.grad(ref, (k, v), grad_outputs=probe.double())
    _, _, grad_error = difference(calculated, truth_grad)
    with torch.no_grad():
        positive = replay(k, v, f, w, p, selected, torch.float32)
        idx = [p - 1, *selected]
        exact = [x[:, idx].transpose(1, 2).flatten(2, 3)[:, None] for x in (k, v)]
        bank_errors = int((rk[:, -1:] != exact[0]).sum() + (rv[:, -1:] != exact[1]).sum())
        bank_errors += int((~ok[:, -1:]).sum()) + int(count[0, -1] != (p - 3) * 16)
        mass = state[..., -1]
        scale = scan.old[:, -1:, ..., -1].abs()
        flagged = mass <= 16 * torch.finfo(torch.float32).eps * scale
        query = q.float()
        g = query.reshape(1, 1, 1, -1, 64)
        expected = feature(g.double()) @ ref
        target_mass = expected[..., -1]
        if not bool((target_mass > 0).all()):
            raise FloatingPointError("invalid positive reference")
        actual_mass = (model.phi(g) @ state)[..., -1]
        replay_mass = (model.phi(g) @ positive)[..., -1]
        keys = torch.cat((exact[0], local_k.float()), 3)
        vals = torch.cat((exact[1], local_v.float()), 3)
        valid = torch.ones(1, 1, 80, dtype=torch.bool, device=device)
        bias = 0.5 + math.log(min(1, 80 / ((p - 3) * 16)))
        scores = ((g.double() @ keys.double().transpose(-1, -2)) / 8).exp()
        answer = (
            (scores @ vals.double() + math.exp(bias) * expected[..., :-1])
            / (scores.sum(-1, keepdim=True) + math.exp(bias) * target_mass[..., None])
        ).reshape_as(query)

        def read(s):
            return model.read_partition(
                query,
                s,
                keys,
                vals,
                valid,
                torch.full_like(query[..., :1], bias),
                count[:, -1:] > 0,
            )[0]

        return dict(
            sum_coordinates=mass.numel(),
            sum_flagged=int(flagged.sum()),
            sum_nonpositive=int((mass <= 0).sum()),
            sum_nonpositive_queries=int((actual_mass <= 0).sum()),
            sum_exact_bank_diff=bank_errors,
            max_state_rel_l2=_relative(state, ref),
            max_replay_state_rel_l2=_relative(positive, ref),
            max_mass_rel=_max((actual_mass - target_mass) / target_mass),
            max_replay_mass_rel=_max((replay_mass - target_mass) / target_mass),
            max_read_abs=_max(read(state) - answer),
            max_replay_read_abs=_max(read(positive) - answer),
            max_gradient_rel_l2=grad_error,
        )


def dense(qsize, ksize, seed, device):
    """A clean append, clean repeat, observed append and right-aligned oracle rows."""
    if not 2 <= qsize < ksize <= 65536 or qsize * ksize > 4096 * 8192:
        raise ValueError("unsafe rectangular append")
    cuda = device.type == "cuda"
    heads, kv, d = (10, 2, 64) if cuda else (4, 2, 8)
    dtype = torch.bfloat16 if cuda else torch.float32
    trace = Trace(device)
    conflict = 0
    # Catch only the known native bias constructor failure before opening an
    # autograd graph. The isolated replacement still traces SDPA itself.
    try:
        with trace.section("forward"):
            attention.causal_lower_right(qsize, ksize)
    except RuntimeError as exc:
        if "Tensor subclass CausalBias" not in str(exc):
            raise
        conflict = 1
    gen = torch.Generator(device=device).manual_seed(seed)

    def tensor(h, n):
        return torch.randn((1, h, n, d), device=device, generator=gen, dtype=dtype)

    q, k, v = (
        x.requires_grad_(True)
        for x in (tensor(heads, qsize), tensor(kv, ksize), tensor(kv, ksize))
    )
    dy = tensor(heads, qsize)

    def observed(t):
        if t is None:
            out = attention.sdpa(q, k, v)
            return out, torch.autograd.grad(out, (q, k, v), dy)
        with t.section("forward"):
            out = attention.sdpa(q, k, v)
        with t.section("backward"):
            grads = torch.autograd.grad(out, (q, k, v), dy)
        return out, grads

    original, base = observed(None)
    again, control = observed(None)
    trace = Trace(device)
    with patch.object(attention, "causal_lower_right", bias_only):
        candidate, grads = observed(trace)
    with torch.no_grad():
        _, _, baseline_error = difference(control, base)
        delta, _, error = difference(grads, base)
        changed = v.detach().clone()
        boundary = qsize // 2
        changed[:, :, ksize - qsize + boundary :] += 3
        altered = attention.sdpa(q, k, changed)
        difference_prefix = _max(altered[:, :, :boundary] - original[:, :, :boundary])
        # Three independent rows include the earliest and latest legal key limits.
        # Avoid constructing a full Q x K reference or a full causal mask.
        expected = []
        for slot in (0, boundary, qsize - 1):
            n = ksize - qsize + slot + 1
            probe = q[:, :, slot : slot + 1].float().reshape(1, kv, heads // kv, d)
            scores = (probe @ k[:, :, :n].float().transpose(-1, -2)) / math.sqrt(d)
            y = F.softmax(scores, -1) @ v[:, :, :n].float()
            expected.append(y.reshape(1, heads, 1, d))
        reference = torch.cat(expected, 2)

        def total(stage, key):
            return sum(op[key] for op in trace.ops[stage].values())

        return dict(
            sum_native_conflict=conflict,
            sum_forward_flops=total("forward", "matrix_flops"),
            sum_backward_flops=total("backward", "matrix_flops"),
            sum_forward_rectangle=total("forward", "fused_attention_rectangle_flops"),
            sum_backward_rectangle=total("backward", "fused_attention_rectangle_flops"),
            sum_forward_diff=int(mismatches(candidate, original) + mismatches(again, original)),
            sum_gradient_diff=delta,
            max_gradient_rel_l2=error,
            max_baseline_grad_rel_l2=baseline_error,
            max_reference_abs=_max(candidate[:, :, [0, boundary, -1]].float() - reference),
            max_future_abs=difference_prefix,
        )


@torch.no_grad()
def prefix(kind, seed, device, width=65536):
    """Mutate the target and suffix, then compare against the deployed prefix API."""
    if not 192 <= width <= 65536 or width % 32:
        raise ValueError("unsafe prefix size")
    if kind == "lexical-persistent":
        options = dict(retrieval="lexical", supervision="none", decoder="diffusion")
    elif kind == "indexed-ar":
        options = dict(retrieval="indexed", supervision="evidence", decoder="ar")
    else:
        raise ValueError("unknown boundary")
    cfg = architecture.preset(
        "tiny",
        **options,
        memory="gated",
        max_seq=width,
        encoder_layers=1,
        denoiser_layers=1,
        copy_dim=64,
        refinement="deterministic",
        rounds=2,
        location="persistent",
    )
    torch.manual_seed(seed)
    m = architecture.build_model(cfg).to(device).eval()
    m.requires_grad_(False)
    x = torch.randint(
        cfg.text_vocab,
        (1, width),
        device=device,
        generator=torch.Generator(device=device).manual_seed(seed),
    )
    # Read at the start of the final cut. The target is one slot after the
    # midpoint of that block. The remaining suffix contains multiple blocks.
    cut = width - (4096 if width >= 8192 else 96)
    slot = 17
    blocks = x[:, cut:].view(1, -1, 32)
    changed = blocks.clone()
    changed[:, 0, slot:] = (changed[:, 0, slot:] + 1) % cfg.text_vocab
    changed[:, 1:] = (changed[:, 1:] + 19) % cfg.text_vocab
    with torch.autocast(
        device.type, dtype=torch.bfloat16, enabled=device.type == "cuda", cache_enabled=False
    ):
        state = m.commit(x[:, :cut], seeds=seed)
        if state.keys.size(1) * 16 != cut:
            raise ValueError("missing prefix")

        def score(y):
            rot = m.rotation(y, cut)
            plan, bank, pages, _, _ = m.prepare(y, rot, False, False, state, seeds=seed)
            noisy = y.clone()
            if cfg.decoder == "diffusion":
                noisy[:, :, slot:] = cfg.mask_id
            level = 1 if cfg.decoder == "ar" else (32 - slot + 7) // 8
            h = m.denoise(noisy, y.new_full(y.shape[:2], level), rot, plan, bank)[0]
            return m.score_slots(h, bank, (slice(None), 0, slot)), pages[:, 0]

        before, selected = score(blocks)
        after, other = score(changed)
        live, _, pages, _ = m.predict(
            state, generate=False, prefix=blocks[:, 0, :slot], seed=seed
        )
        return dict(
            sum_route_diff=int((selected != other).sum() + (selected != pages).sum()),
            sum_forbidden=int(((selected >= cut // 16 - 1) | (selected < -1)).sum()),
            sum_prefix_prediction_diff=int((before.argmax(-1) != live.argmax(-1)).sum()),
            max_future_abs=_max(after - before),
            max_live_abs=_max(live - before),
        )
