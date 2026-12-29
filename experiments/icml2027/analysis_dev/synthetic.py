"""Cheap positive control for the memory read, independent of any text panel.

Regenerate random bindings on every update. No answer is injected into a live
read. Only the explicit oracle evaluation replaces a selected page.
"""

import argparse
from pathlib import Path
import torch
from torch.nn import functional as F
import architecture as arch
from data import save, sha


def streams(seed, batch=8, n=512):
    if n % 32 or n < 256 or n > 1536:
        raise ValueError("use 8..48 blocks")
    rng = torch.Generator().manual_seed(seed)
    s = n // 32
    keys = torch.rand(batch, 48, generator=rng).argsort(1)[:, :s]
    answers = torch.randint(48, 64, (batch, s), generator=rng)
    x = torch.randint(64, 96, (batch, s, 32), generator=rng)
    x[:, :, :8] = keys[:, :, None]
    x[:, :, 8:12] = answers[:, :, None]
    label = torch.zeros_like(x, dtype=torch.bool)
    pages = torch.full((batch, s, 2), -1, dtype=torch.long)
    for t in range(6, s, 3):
        # Choose only a clean source block. Queries never overwrite one.
        choices = [i for i in range(t - 2) if i < 6 or i % 3 != 0]
        p = torch.tensor(choices)[torch.randint(len(choices), (batch,), generator=rng)]
        r = torch.arange(batch)
        x[:, t - 1, -8:] = keys[r, p, None]
        x[:, t, :4] = answers[r, p, None]
        label[:, t, :4] = True
        pages[:, t, 0] = p * 2
    return x.flatten(1), label.flatten(1), pages


def evaluate(model, seed, examples=128):
    model.eval()
    rows = []
    with torch.inference_mode():
        for i in range(0, examples, 8):
            x, _, pages = streams(seed + i)
            # A completely hidden final answer and on-policy retrieval. Use
            # one query per stream, avoiding any generation of earlier labels.
            past = model.commit(x[:, :-32])
            gold = x[:, -32:-28]
            required = pages[:, -1, :1]
            assert torch.all(required >= 0)
            first, y, selected, _ = model.predict(past, seed=seed + i)
            companion = torch.where(selected[:, :1] == required, selected[:, 1:], selected[:, :1])
            forced = torch.cat((required, companion), 1).unsqueeze(1)
            oracle, oy, _, _ = model.predict(past, seed=seed + i, diagnostics={"force": forced})
            ce = F.cross_entropy(first, gold[:, 0], reduction="none")
            oce = F.cross_entropy(oracle, gold[:, 0], reduction="none")
            rows.append(
                torch.stack(
                    [
                        (selected == required).any(1),
                        (first.argmax(1) == gold[:, 0]),
                        (y[:, :4] == gold).all(1),
                        ce,
                        (oy[:, :4] == gold).all(1),
                        oce,
                    ],
                    1,
                )
            )
    names = ("hit", "first_accuracy", "exact", "first_nll", "oracle_exact", "oracle_first_nll")
    model.train()
    return dict(zip(names, torch.cat(rows).mean(0).tolist(), strict=True))


def run(arm, steps=400):
    if arm not in ("gain", "evidence", "loop"):
        raise ValueError(arm)
    torch.manual_seed(740)
    cfg = arch.preset(
        "tiny",
        supervision="gain" if arm == "gain" else "evidence",
        refinement="deterministic" if arm == "loop" else "none",
        rounds=2 if arm == "loop" else 1,
    )
    model = arch.build_model(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, betas=(0.9, 0.95))
    records = []
    for step in range(1, steps + 1):
        x, active, evidence = streams(100000 + step)
        opt.zero_grad(set_to_none=True)
        cost, routing, _, _ = model(
            x,
            *arch.corruption(x, active, 200000 + step),
            evidence=evidence,
            ck=False,
            policy=(0, 128, 0),
        )
        loss = cost.sum() / active.sum() + 0.25 * routing.mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        if step in (1, 100, 200, 400, steps):
            score = evaluate(model, 900000)
            records.append(dict(step=step, **score))
            print(arm, step, score, flush=True)
    return dict(
        arm=arm,
        positions=8 * 512 * steps,
        params=sum(p.numel() for p in model.parameters()),
        measurements=records,
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--steps", type=int, default=400)
    args = a.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    for name in ("gain", "evidence", "loop"):
        result = run(name, args.steps)
        result.update(
            examples=128, torch=str(torch.__version__), source=sha(__file__), split="synthetic"
        )
        save(args.out / (name + ".json"), result)
