"""Independent positive replay and bounded FP32 exclusion stress tests on CPU."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import model
import torch
import torch.nn.functional as F
from architecture import archive, memory


def feature(x):
    """Use no pilot feature or state helper on the reference path."""
    scale = math.sqrt(x.size(-1) / 2)
    return torch.cat((x.softmax(-1), (-x).softmax(-1)), -1) * scale


def replay(k, v, forget, write, read_at, selected, dtype):
    """Replay all prefixes once for this diagnostic query, omitting only exact writes.

    A promoted page still decays all previous writes. Removing its decay would
    silently grant extra weight to background pages before it.
    """
    omit = {read_at - 1, *selected}
    keys = feature(k[:, :read_at].to(dtype))
    values = F.pad(v[:, :read_at].to(dtype), (0, 1), value=1.0)
    pages = keys.transpose(-1, -2) @ values
    state = torch.zeros_like(pages[:, 0])
    for j in range(read_at):
        state = state * forget[:, j].to(dtype)
        if j not in omit:
            state = state + write[:, j].to(dtype) * pages[:, j]
    return state[:, None]


def workload(kind, seed):
    g = torch.Generator().manual_seed(seed)
    p = 4 if kind == "adversarial" else 64
    warm = kind == "initial"

    def random(*dims):
        return torch.randn(dims, generator=g)

    keys = random(1, p + 2, 1, 16, 64)
    values = random(*keys.shape).bfloat16()
    q = random(1, 1, 5, 32, 64)
    if kind == "adversarial":
        keys.zero_()
        keys[..., 0] = -8
        keys[:, 1:3, ..., 0] = 8
        q.zero_()
        q[..., 0] = 8
    k = F.rms_norm(keys, (64,), eps=1e-6).bfloat16()
    q = F.rms_norm(q, (64,), eps=1e-6).bfloat16()
    selected = [p - 2, p - 3]
    if warm:
        # Diverse distant reads independent of keys and values.
        selected = torch.randperm(p - 1, generator=g)[:2].tolist()
    logits = random(1, p + 2, 1, 128, 1)
    fs = 5 + logits * 0.25 if warm else torch.full_like(logits, -10.0)
    if kind in ("contrast", "adversarial"):
        ws = torch.full_like(logits, -12.0)
        ws[:, selected] = 8.0
    elif kind in ("initial", "decay"):
        ws = 3 + 0.25 * random(*logits.shape)
    else:
        raise ValueError("unknown workload")
    f = 0.8 + 0.2 * fs.bfloat16().float().sigmoid()
    w = 1e-4 + (1 - 1e-4) * ws.bfloat16().float().sigmoid()
    local_k = F.rms_norm(random(1, 1, 1, 32, 64), (64,), eps=1e-6).bfloat16()
    local_v = random(1, 1, 1, 32, 64).bfloat16()
    return p, selected, k, values, q, f, w, local_k, local_v


def relative_l2(x, y):
    return ((x.double() - y).norm() / y.norm()).item()


def measure(case, seed):
    p, selected, k, v, q, f, w, local_k, local_v = workload(case, seed)
    pos = torch.arange(0, p + 2, 2)
    chosen = torch.stack(((pos - 2).clamp_min(-1), (pos - 3).clamp_min(-1)), -1)[None]
    chosen[0, -1] = torch.tensor(selected)
    per = model.state_of(k, v)
    keys, values = archive.Pages((k,)), archive.Pages((v,))
    scan = memory.scan(per, f, w)
    state, rk, rv, ok, count = memory.partition(scan, pos, chosen, keys, values, "surviving")
    state = state[:, -1:]
    # Build the reference exact bank from IDs, independently of archive.fetch.
    ids = [p - 1, *selected]
    exact = [x[:, ids].transpose(1, 2).flatten(2, 3)[:, None] for x in (k, v)]
    assert torch.equal(rk[:, -1:], exact[0]) and torch.equal(rv[:, -1:], exact[1])
    assert bool(ok[:, -1:].all()) and count[0, -1].item() == (p - 3) * 16
    ref = replay(k, v, f, w, p, selected, torch.float64)
    positive = replay(k, v, f, w, p, selected, torch.float32)
    query = q.float()
    grouped = query.reshape(1, 1, 1, -1, 64)
    mass0 = (model.phi(grouped) @ state)[..., -1]
    mass1 = (model.phi(grouped) @ positive)[..., -1]
    background = feature(grouped.double()) @ ref
    truth = background[..., -1]
    assert torch.all(truth > 0) and torch.all(mass1 > 0)
    estimate = state[..., -1]
    scale = scan.old[:, -1:, ..., -1].abs()
    danger = estimate <= 16 * torch.finfo(torch.float32).eps * scale
    # Match the current decoder's 48 retrieved and 32 block-local slots.
    k_all = torch.cat((exact[0], local_k), 3)
    v_all = torch.cat((exact[1], local_v), 3)
    valid = torch.ones(1, 1, 80, dtype=torch.bool)
    log_scale = 0.5 + math.log(min(1, 80 / ((p - 3) * 16)))
    score = ((grouped.double() @ k_all.double().transpose(-1, -2)) / 8).exp()
    answer = (
        (score @ v_all.double() + math.exp(log_scale) * background[..., :-1])
        / (score.sum(-1, keepdim=True) + math.exp(log_scale) * truth[..., None])
    ).reshape_as(query)

    def read(h):
        return model.read_partition(
            query,
            h,
            k_all,
            v_all,
            valid,
            torch.full_like(query[..., :1], log_scale),
            count[:, -1:] > 0,
        )[0]

    actual = read(state)
    isolated = read(ref.float())
    guarded = read(positive) if danger.any() else actual
    assert torch.isfinite(actual).all() and torch.isfinite(guarded).all()
    report = dict(
        mass_coordinates=estimate.numel(),
        negative_coordinates=(estimate < 0).sum().item(),
        zero_coordinates=(estimate == 0).sum().item(),
        queries=mass0.numel(),
        negative_queries=(mass0 < 0).sum().item(),
        zero_queries=(mass0 == 0).sum().item(),
        guard_flags=danger.any().item(),
        bf16_changes=(actual.bfloat16() != isolated.bfloat16()).sum().item(),
        read_elements=actual.numel(),
        max_relative_state_l2=relative_l2(state, ref),
        max_replay_relative_state_l2=relative_l2(positive, ref),
        max_relative_mass=((mass0.double() - truth).abs() / truth).max().item(),
        max_replay_relative_mass=((mass1.double() - truth).abs() / truth).max().item(),
        max_read_abs_vs_fp64=(actual.double() - answer).abs().max().item(),
        max_guarded_read_abs_vs_fp64=(guarded.double() - answer).abs().max().item(),
        max_read_abs_from_state=(actual - isolated).abs().max().item(),
    )
    if case == "adversarial":
        fifo = memory.scan(per, f, w, width=16)
        bank = memory.partition(fifo, pos, chosen, keys, values, "evicted")[0][:, -1:]
        fifo_mass = (model.phi(grouped) @ bank)[..., -1]
        report.update(
            raw_mass=mass0.flatten()[0].item(),
            positive_replay=mass1.flatten()[0].item(),
            fp64_reference=truth.flatten()[0].item(),
            evicted_mass=fifo_mass.flatten()[0].item(),
        )
    return report


def aggregate(kind, samples):
    rows = [measure(kind, seed) for seed in range(1, samples + 1)]
    return {k: (max if k.startswith("max_") else sum)(row[k] for row in rows) for k in rows[0]}


@torch.no_grad()
def audit(samples=16):
    if type(samples) is not int or not 1 <= samples <= 64:
        raise ValueError("choose between 1 and 64 synthetic samples")
    torch.set_num_threads(1)
    return dict(
        device="cpu",
        torch_version=str(torch.__version__),
        source={
            m.__name__: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()
            for m in (model, archive, memory)
        },
        samples_per_workload=samples,
        adversarial=measure("adversarial", 17),
        random={kind: aggregate(kind, samples) for kind in ("initial", "decay", "contrast")},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=16)
    print(json.dumps(audit(parser.parse_args().samples), indent=2, sort_keys=True, allow_nan=False))
