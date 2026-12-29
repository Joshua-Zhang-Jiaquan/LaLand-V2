"""Synthetic mechanism check with paired ablations of a trained copy head."""

import argparse
from pathlib import Path

import torch
import architecture as arch
from data import save, sha
from .synthetic import streams, evaluate


def shifted(seed):
    x, _, pages = streams(seed)
    blocks = x.view(8, -1, 32)
    rng = torch.Generator().manual_seed(2 * seed + 777)
    shift = torch.randint(1, 5, blocks.shape[:2], generator=rng)
    shift.masked_fill_(pages[:, :, 0] >= 0, 0)
    offsets = (torch.arange(16) - shift[..., None]) % 16
    blocks[:, :, :16] = blocks[:, :, :16].gather(2, offsets)
    return x, pages


@torch.no_grad()
def robustness(model, seed=900000):
    values = []
    model.eval()
    for i in range(0, 128, 8):
        x, pages = shifted(seed + i)
        state = model.commit(x[:, :-32])
        _, y, pair, _ = model.predict(state, seed=seed + i)
        values.append(
            torch.stack([(pair == pages[:, -1, :1]).any(1), (y[:, :4] == x[:, -32:-28]).all(1)], 1)
        )
    return dict(zip(("hit", "exact"), torch.cat(values).float().mean(0).tolist(), strict=True))


def train(loop):
    torch.manual_seed(740)
    cfg = arch.preset(
        "tiny",
        supervision="evidence",
        refinement="deterministic" if loop else "none",
        rounds=2 if loop else 1,
        copy_dim=64,
    )
    model = arch.build_model(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, betas=(0.9, 0.95))
    records = []
    for step in range(1, 401):
        x, active, evidence = streams(100000 + step)
        opt.zero_grad(set_to_none=True)
        ce, router, _, _ = model(
            x,
            *arch.corruption(x, active, 200000 + step),
            evidence=evidence,
            ck=False,
            policy=(0, 128, 0),
        )
        loss = ce.sum() / active.sum() + 0.25 * router.mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        if step in (1, 100, 200, 400):
            records.append(dict(step=step, **evaluate(model, 900000)))
            print("loop", loop, records[-1], flush=True)
    off = arch.load_without_copy(cfg, model.state_dict())
    return dict(
        loop=loop,
        positions=400 * 8 * 512,
        measurements=records,
        head_off=evaluate(off, 900000),
        shifted=robustness(model),
        shifted_off=robustness(off),
        split="synthetic",
        examples=128,
        params=sum(p.numel() for p in model.parameters()),
        torch=str(torch.__version__),
        source=sha(__file__),
        generator=sha(Path(__file__).with_name("synthetic.py")),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    for name, loop in [("copy", False), ("copy-loop", True)]:
        save(args.out / (name + ".json"), train(loop))
