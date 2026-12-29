"""Synthetic, generated rows only. Exercise real streamed recomputation and optimizer steps."""

import argparse
from contextlib import nullcontext
from dataclasses import asdict
import json
import os

import torch
from torch.utils._python_dispatch import TorchDispatchMode

import architecture
import controls
from .candidate import Conventional, Research, require
from .traffic import row as counts


class CastCounter(TorchDispatchMode):
    """Observe the actual FP32 -> BF16 conversions from the tied table's storage."""

    def __init__(self, model):
        super().__init__()
        self.ptr = model.table.weight.data_ptr()
        self.shape = (model.cfg.text_vocab, model.cfg.embed_width)
        self.backward = False
        self.calls = [0, 0]

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kw = kwargs or {}
        if func is torch.ops.aten._to_copy.default and kw.get("dtype") == torch.bfloat16:
            x = args[0]
            if x.shape == self.shape and x.dtype == torch.float32 and x.data_ptr() == self.ptr:
                self.calls[int(self.backward)] += 1
        return func(*args, **kw)


def exact(a, b, key):
    if isinstance(a, torch.Tensor):
        require(
            isinstance(b, torch.Tensor)
            and a.shape == b.shape
            and a.dtype == b.dtype
            and bool(torch.isfinite(a).all())
            and bool(torch.isfinite(b).all()),
            key + " shape, dtype or finiteness",
        )

        def raw(t):
            return t.detach().contiguous().reshape(-1).view(torch.uint8)

        require(torch.equal(raw(a), raw(b)), key + " bytes")
    elif isinstance(a, dict):
        require(isinstance(b, dict) and set(a) == set(b), key + " keys")
        for k in a:
            exact(a[k], b[k], f"{key}/{k}")
    elif isinstance(a, (list, tuple)):
        require(type(a) == type(b) and len(a) == len(b), key + " length")
        for j, (x, y) in enumerate(zip(a, b, strict=True)):
            exact(x, y, f"{key}/{j}")
    else:
        require(type(a) == type(b) and a == b, key + " value")


LENGTH = 256
SEGMENT = 64
GROUP = 2
CASES = ("lexical", "loop", "ar", "control")


def pair(kind):
    require(kind in CASES, "invalid fixture")
    if kind == "control":
        c = controls.preset("tiny", "window", ce_chunk=13)
        base, trial = controls.Control(c), Conventional(c)
    else:
        options = dict(ce_chunk=13)
        if kind == "loop":
            options.update(
                memory="gated", retrieval="indexed", refinement="deterministic", rounds=2
            )
        else:
            options.update(
                retrieval="lexical",
                supervision="none",
                copy_dim=64,
                hierarchy=kind != "ar",
                decoder="ar" if kind == "ar" else "diffusion",
            )
        c = architecture.preset("tiny", **options)
        base, trial = architecture.Model(c), Research(c)
    trial.load_state_dict(base.state_dict(), strict=True)
    return base.train(), trial.train()


def sample(c, seed, sparse):
    gen = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, c.text_vocab, (1, LENGTH), generator=gen)
    ids[0, ::17] = c.text_vocab - 1
    ids[0, 1::17] = 0
    answers = torch.zeros_like(ids, dtype=torch.bool)
    if sparse:
        answers[0, 135:139] = True
        answers[0, 234:238] = True
    return ids, *architecture.corruption(ids, answers, seed, decoder=c.decoder)


def gradients(model):
    values = {}
    for name, p in model.named_parameters():
        require((p.grad is not None) == p.requires_grad, name + " missing or unexpected gradient")
        if p.requires_grad:
            require(
                p.grad.shape == p.shape and p.grad.dtype == p.dtype == torch.float32,
                name + " unexpected gradient layout",
            )
        values[name] = p.grad
    return values


def adam(model, opt, step):
    expected = {p for p in model.parameters() if p.requires_grad}
    require(set(opt.state) == expected, "wrong AdamW parameter inventory")
    for p in expected:
        state = opt.state[p]
        require(
            set(state) == {"step", "exp_avg", "exp_avg_sq"}
            and state["step"].ndim == 0
            and float(state["step"]) == step,
            "wrong AdamW cursor",
        )
        for name in ("exp_avg", "exp_avg_sq"):
            value = state[name]
            require(value.dtype == torch.float32 and value.shape == p.shape, "wrong AdamW moments")
    return opt.state_dict()


def run(model, data, enabled):
    tracker = CastCounter(model)
    with tracker, model.one_row() if enabled else nullcontext() as stats:
        with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
            values = model(*data, segment=SEGMENT, group=GROUP)
            objective = (
                values[0].sum() / LENGTH + 0.05 * values[1].mean() + 0.01 * values[-1].mean()
            )
        tracker.backward = True
        objective.backward()
    return values, tracker.calls, stats


def replay(kind, steps=2):
    require(
        torch.get_num_threads() == 1 and type(steps) is int and 1 <= steps <= 2,
        "invalid test settings",
    )
    torch.manual_seed(51213)
    base, trial = pair(kind)
    models = (base, trial)
    opts = [torch.optim.AdamW(m.parameters(), lr=0.0003, foreach=False) for m in models]
    records = []
    for s in range(steps):
        for opt in opts:
            opt.zero_grad(set_to_none=True)
        for sparse in (False, True):
            data = sample(base.cfg, 614 + 2 * s + int(sparse), sparse)
            active = [int(x.count_nonzero()) for x in data[-1].flatten().split(SEGMENT)]
            require(not sparse or active[:2] == [0, 0], "missing empty cuts")
            expected = counts(active, base.cfg.embed_width, base.cfg.ce_chunk, base.cfg.text_vocab)
            ref, rc, _ = run(base, data, False)
            out, cc, stats = run(trial, data, True)
            exact(ref, out, "outputs")
            exact(gradients(base), gradients(trial), "gradients")
            require(
                base.table.weight.grad is not None and base.table.weight.grad.abs().max() > 0,
                "empty master gradient",
            )
            require(
                rc[0] == stats.forward == expected["calls"]
                and rc[1] == stats.replay > 0
                and cc == [1, 0]
                and stats.bytes == expected["retained_bytes"],
                "unverified cast counts",
            )
            records.append(
                dict(
                    step=s + 1,
                    targets=active,
                    original_casts=rc,
                    candidate_casts=cc,
                    **asdict(stats),
                )
            )
        exact(
            *[
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
                for m in models
            ],
            "clip",
        )
        exact(gradients(base), gradients(trial), "clipped gradients")
        for opt in opts:
            opt.step()
        exact(base.state_dict(), trial.state_dict(), "updated parameters")
        exact(adam(base, opts[0], s + 1), adam(trial, opts[1], s + 1), "optimizer")
    return dict(
        case=kind,
        gradient_tensors=sum(p.grad is not None for p in base.parameters()),
        updates=steps,
        bitwise_equal=True,
        rows=records,
    )


def main():
    cli = argparse.ArgumentParser(allow_abbrev=False)
    cli.parse_args()
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU only")
    print(
        json.dumps(
            dict(
                device="cpu",
                backend=str(torch.__version__),
                fixture="synthetic",
                cases=[replay(k) for k in CASES],
                segment=SEGMENT,
                group=GROUP,
                length=LENGTH,
                hardware_qualified=False,
            ),
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
