"""CPU-only positive control with random eight-token keys and distinct four-token replies.

This probes the already specified copy arm. It reads no corpus, checkpoint or evaluation files.
"""

import argparse
import json
import time
from pathlib import Path

import torch
from torch.nn import functional as F

import architecture


def streams(seed, batch=8):
    """Fresh keys, replies and filler on every draw. Never reuse a queried source."""
    g = torch.Generator().manual_seed(seed)
    s = 16
    keys = torch.rand(batch, s, 48, generator=g).argsort(-1)[..., :8]
    replies = 48 + torch.rand(batch, s, 16, generator=g).argsort(-1)[..., :4]
    # Avoid a second copy of an entire answer within the same document.
    while True:
        duplicate = (replies[:, None] == replies[:, :, None]).all(-1).tril(-1).any(-1)
        if not duplicate.any():
            break
        replies[duplicate] = (
            48 + torch.rand(int(duplicate.sum()), 16, generator=g).argsort(-1)[..., :4]
        )
    x = torch.randint(64, 96, (batch, s, 32), generator=g)
    x[:, :, :8] = keys
    x[:, :, 8:12] = replies
    label = torch.zeros_like(x, dtype=torch.bool)
    evidence = torch.full((batch, s, 2), -1, dtype=torch.long)
    used = torch.zeros(batch, s, dtype=torch.bool)
    used[:, 6::3] = True
    row = torch.arange(batch)
    for t in range(6, s, 3):
        scores = torch.rand(batch, s, generator=g)
        p = scores.masked_fill(used | (torch.arange(s) >= t - 2), -1).argmax(1)
        used[row, p] = True
        x[:, t - 1, -8:] = keys[row, p]
        x[:, t, :4] = replies[row, p]
        label[:, t, :4] = True
        evidence[:, t, 0] = p * 2
    return x.flatten(1), label.flatten(1), evidence


def summary(first, y, gold):
    match = y[:, :4] == gold
    return torch.stack(
        (
            (first.argmax(-1) == gold[:, 0]).float(),
            match.float().mean(-1),
            match.all(-1).float(),
            F.cross_entropy(first, gold[:, 0], reduction="none"),
        ),
        1,
    )


@torch.inference_mode()
def evaluate(model, rows=128, seed=900000):
    model.eval()
    arms = {}
    route = []
    for i in range(0, rows, 8):
        ids, _, evidence = streams(seed + i)
        # The final query sees exactly the 480 clean prefix tokens.
        state = model.commit(ids[:, :-32])
        seeds = list(range(seed + i, seed + i + 8))
        first, y, pages, _ = model.predict(state, seed=seeds)
        target = ids[:, -32:-28]
        required = evidence[:, -1, :1]
        if not (required >= 0).all():
            raise ValueError("missing evaluation evidence")
        hit = pages == required
        route.append(torch.cat((hit.any(-1, keepdim=True), hit), 1))
        arms.setdefault("live", []).append(summary(first, y, target))
        other = torch.where(hit[:, :1], pages[:, 1:], pages[:, :1])
        correct = torch.cat((required, other), 1).unsqueeze(1)
        wrong = torch.arange(28, device=ids.device).expand(8, -1)
        wrong = wrong.masked_fill(wrong == required, -1).topk(2, dim=1).values.unsqueeze(1)
        for name, diagnostics in [
            ("correct_first", {"force": correct}),
            ("correct_second", {"force": correct.flip(-1)}),
            ("head_off", {"no_copy": True}),
            ("correct_head_off", {"force": correct, "no_copy": True}),
            ("wrong", {"force": wrong}),
            ("correct_shuffled", {"force": correct, "shuffle": True}),
        ]:
            out = model.predict(state, seed=seeds, diagnostics=diagnostics)
            arms.setdefault(name, []).append(summary(out[0], out[1], target))
    measurements = {}
    for name, values in arms.items():
        combined = torch.cat(values)
        measurements[name] = dict(
            zip(
                ("first_accuracy", "token_accuracy", "exact", "first_nll"),
                combined.mean(0).tolist(),
                strict=True,
            )
        )
    model.train()
    hit = torch.cat(route).float().mean(0).tolist()
    return dict(page_hit=hit[0], first_page=hit[1], second_page=hit[2], reads=measurements)


def run(steps=400):
    torch.set_num_threads(1)
    torch.manual_seed(740)
    c = architecture.preset("tiny", copy_dim=64, supervision="evidence")
    m = architecture.build_model(c)
    opt = torch.optim.AdamW(m.parameters(), lr=0.003, betas=(0.9, 0.95))
    records = []
    start = time.perf_counter()
    for step in range(1, steps + 1):
        x, active, evidence = streams(100000 + step)
        opt.zero_grad(set_to_none=True)
        cost, route, _, _ = m(
            x,
            *architecture.corruption(x, active, 200000 + step),
            ck=False,
            policy=(0, 128, 0),
            evidence=evidence,
        )
        loss = cost.sum() / active.sum() + 0.25 * route.mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        if step in (1, 100, 200, 400, steps):
            score = evaluate(m)
            records.append(dict(step=step, **score))
            print(
                json.dumps(
                    dict(
                        step=step,
                        elapsed=round(time.perf_counter() - start, 1),
                        hit=score["page_hit"],
                        exact={k: v["exact"] for k, v in score["reads"].items()},
                    )
                ),
                flush=True,
            )
    return dict(
        kind="synthetic distinct binding",
        torch=str(torch.__version__),
        seed=740,
        rows=128,
        positions=8 * 512 * steps,
        parameters=sum(p.numel() for p in m.parameters()),
        records=records,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=400)
    args = parser.parse_args()
    if args.out.exists() or not 1 <= args.steps <= 400:
        raise ValueError("use a fresh destination and 1–400 steps")
    args.out.write_text(
        json.dumps(run(args.steps), indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
