"""Block-at-a-time differentiable replay against packed and nested stream training."""

from types import SimpleNamespace
import torch
from torch.nn import functional as F

import model as block
from architecture import preset, build_model, corruption, extract_teacher
from training.objective import Batch, combine
from .recurrence import error


LEXICAL = dict(retrieval="lexical", supervision="none", copy_dim=64)
POINTER = dict(retrieval="exhaustive", supervision="evidence", copy_dim=64)
DET = dict(refinement="deterministic", rounds=2)
LATENT = dict(refinement="diffusion", rounds=2)
# Explicit overrides mirror the frozen campaign on the tiny model.
VARIANTS = {
    "07": dict(POINTER, copy_dim=0),
    "08": POINTER,
    "09": dict(POINTER, memory="forget"),
    "10": dict(POINTER, memory="write"),
    "11": dict(POINTER, memory="gated"),
    "12": dict(POINTER, adjusted=False),
    "13": dict(POINTER, memory="gated", adjusted=False),
    "14": dict(POINTER, retrieval="indexed"),
    "15": dict(LEXICAL, retrieval="recent"),
    "16": dict(LEXICAL, retrieval="none", copy_dim=0),
    "17": LEXICAL,
    "18": dict(POINTER, correction="subtract"),
    "19": dict(POINTER, correction="uncorrected"),
    "20": dict(POINTER, correction="evicted"),
    "21": dict(LEXICAL, **DET),
    "22": dict(LEXICAL, **DET, location="persistent"),
    "23": dict(LEXICAL, **LATENT),
    "24": dict(LEXICAL, **LATENT, location="persistent"),
    "25": dict(LEXICAL, decoder="ar"),
    "26": dict(LEXICAL, **DET, decoder="ar"),
    "27": dict(LEXICAL, hierarchy=False),
    "28": dict(LEXICAL, **DET, hierarchy=False),
    "29": dict(LEXICAL, hierarchy=False, decoder="ar"),
    "30": dict(LEXICAL, **DET, hierarchy=False, decoder="ar"),
    "31": dict(LEXICAL, refinement="deterministic", rounds=1),
    "32": dict(LEXICAL, refinement="deterministic", rounds=4),
    "33": dict(LEXICAL, **DET, tied=False),
    "stress": dict(
        LEXICAL, **LATENT, location="persistent", decoder="ar", hierarchy=False, memory="gated"
    ),
}
SEEDS = (106, 107, 108, 109)


def build(name):
    torch.manual_seed(42)
    return build_model(preset("tiny", **VARIANTS[name])).train()


def example(m, n=224):
    # Three plain streams and one linked stream. Its only nonzero answer
    # weights are in the last chunk. Earlier writes must receive gradients.
    g = torch.Generator().manual_seed(932)
    x = torch.randint(16, 96, (4, n), generator=g)
    x[:, :12] = torch.arange(12)
    x[:, -40:-32] = torch.arange(8)
    x[:, -32:-28] = torch.arange(8, 12)
    answers = torch.zeros_like(x, dtype=torch.bool)
    answers[-1, -32:-28] = True
    noise = [
        corruption(x[i : i + 1], answers[i : i + 1], seed, decoder=m.cfg.decoder)
        for i, seed in enumerate(SEEDS)
    ]
    rows = (x, *(torch.cat(a) for a in zip(*noise, strict=True)))
    labels = torch.full((4, n // 32, 2), -1, dtype=torch.long)
    labels[-1, -1, 0] = 0
    teacher = None
    if m.cfg.refinement == "diffusion":
        teacher = block.LaLaLanD(block.tiny(True)).eval()
        target = extract_teacher(teacher, x)
        assert not target.requires_grad
        teacher = target.requires_grad_(True)
    return rows, labels, teacher


def direct_ce(m, h, bank, y):
    # Compute the vocabulary and duplicate-summed pointer likelihood
    # directly in probability space on every tiny-vocabulary position.
    vocab = m.logits(h).float().softmax(-1).gather(-1, y[..., None]).squeeze(-1)
    if m.copy_head is None:
        return -vocab.log()
    read = bank[5]
    parts = m.copy_head.terms(h, read)
    match = (read.ids.unsqueeze(2) == y[..., None]) & read.valid.unsqueeze(2)
    address = (parts.pointer.exp() * match).sum(-1)
    return -(parts.log_keep.exp() * vocab + parts.log_copy.exp() * address).log()


def unroll(m, rows, teacher):
    x, mask, t, w = rows
    batch, n = x.shape
    carry = None
    aux = []
    readouts = []
    costs = []
    traces = []
    router = x.new_zeros(batch, dtype=torch.float32)
    hook = None
    if m.refiner is not None:
        hook = m.refiner.register_forward_hook(lambda module, args, out: aux.append(out[3]))
    try:
        for j in range(n // 32):
            clean = x[:, j * 32 : (j + 1) * 32].unsqueeze(1)
            unknown = torch.full_like(clean, m.cfg.mask_id)
            rot = m.rotation(unknown, 32 * j)
            target = None if teacher is None else teacher[:, 32 * j : 32 * (j + 1)].unsqueeze(1)
            plan, bank, chosen, _, probe = m.prepare(
                unknown, rot, False, False, carry, seeds=SEEDS, teacher=target, read_only=True
            )
            noisy = (
                clean
                if m.cfg.decoder == "ar"
                else clean.masked_fill(mask[:, j : j + 1], m.cfg.mask_id)
            )
            h, _, mass = m.denoise(noisy, t[:, j : j + 1], rot, plan, bank)
            costs.append((direct_ce(m, h, bank, clean) * w[:, j : j + 1]).sum((1, 2)))
            traces.append(chosen)
            readouts.append(mass)
            if j == n // 32 - 1 and m.cfg.supervision == "evidence":
                # At 12 historical pages the uniform training negatives cover
                # the complete nonrecent prefix. Only the last row has a label.
                assert j == 6 and m.refiner is None
                q = F.normalize(m.router.q(plan[-1].mean(1)).float(), dim=-1, eps=1e-6)
                keys = carry.route.dense()[-1, : 2 * j - 1]
                scores = 8 * (keys * q).sum(-1)
                router = F.pad(-scores.log_softmax(0)[:1], (batch - 1, 0))
            # A completed clean block updates history exactly once. The public
            # commit method is inference-only, so use the same prepare path
            # without its @no_grad wrapper to retain the full backward graph.
            carry = m.prepare(
                clean, rot, False, False, carry, True, seeds=SEEDS, prepared_latent=probe.proposals
            )
    finally:
        if hook is not None:
            hook.remove()
    ce = torch.stack(costs).sum(0)
    if aux:
        assert len(aux) == n // 32
    state = torch.stack(aux).mean(0) if aux else torch.zeros_like(ce)
    objective = (
        0.95 * ce[:-1].sum() / (3 * n)
        + 0.05 * ce[-1] / 4
        + 0.05 * router.mean()
        + 0.01 * state.mean()
    )
    return (ce, router, torch.stack(readouts).mean(), state), objective, torch.cat(traces, 1)


def run(m, rows, labels, target, mode, bf16=False):
    m.zero_grad(set_to_none=True)
    use_labels = m.cfg.supervision == "evidence"
    weights = SimpleNamespace(
        answer_weight=0.05,
        router_weight=0.05 if use_labels else 0.0,
        state_weight=0.01 if target is not None else 0.0,
        answer_norm=True,
        router_norm=True,
    )
    global_batch = Batch(rows[0].size(1), 4, 3, 4)
    linked = torch.tensor([False, False, False, True])
    parts = []
    # Streaming ranks normally process a singleton row per backward, using
    # global batch denominators. The 4-row stream stresses nested replay too.
    for section in [slice(i, i + 1) for i in range(4)] if mode == "singleton" else [slice(4)]:
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16, cache_enabled=False):
            if mode == "online":
                out, objective, _ = unroll(m, rows, target)
            else:
                opts = dict(policy=(1, 37, 1)) if mode == "packed" else dict(segment=64, group=2)
                out = m(
                    *(item[section] for item in rows),
                    seeds=SEEDS[section],
                    evidence=labels[section] if use_labels else None,
                    teacher=target[section] if target is not None else None,
                    ck=mode != "no_checkpoint",
                    **opts,
                )
                objective, _ = combine(out, linked[section], global_batch, weights, 1)
        objective.backward()
        parts.append(tuple(v.detach() for v in (*out, objective)))
    assert target is None or target.grad is None
    observed = {}
    for name, p in m.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all(), (name, mode)
            observed[name] = p.grad.detach().clone()
    ce, router, mass, aux, loss = zip(*parts, strict=True)
    return (
        torch.cat(
            [
                torch.cat(ce),
                torch.cat(router),
                torch.stack(mass).mean().view(1),
                torch.cat(aux),
                torch.stack(loss).sum().view(1),
            ]
        ),
        observed,
    )


def compare(name, bf16=False, extra=None):
    m = build(name)
    rows, labels, target = example(m)
    base, gold = run(m, rows, labels, target, "online", bf16)
    vector = lambda g: torch.cat([v.flatten() for v in g.values()])
    result = {}
    if extra is None:
        extra = name in ("09", "11", "17", "22", "23", "24", "30", "stress")
    for mode in ("packed", "stream", "singleton") if extra else ("packed", "stream"):
        scores, grads = run(m, rows, labels, target, mode, bf16)
        assert grads.keys() == gold.keys()
        errors = {k: error(v, gold[k])["max_abs"] for k, v in grads.items()}
        result[mode] = dict(
            loss_abs=float((scores[-1] - base[-1]).abs()),
            output=error(scores, base),
            grad=error(vector(grads), vector(gold)),
            worst_gradient=max(errors, key=errors.get),
            tensors=len(grads),
        )
        if extra and mode == "stream":
            no_ck, naive = run(m, rows, labels, target, "no_checkpoint", bf16)
            result[mode]["checkpoint_max_abs"] = max(
                error(scores, no_ck)["max_abs"], error(vector(grads), vector(naive))["max_abs"]
            )
    return result
