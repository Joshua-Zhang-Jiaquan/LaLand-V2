"""Greedy AR reads on neural counterfactuals, with no change to writer history."""

import numpy as np
import torch

from data import check
from evaluation import linked
from remote_cues.intervention import prepare, losses
from . import lookup
from .routes import CONDITIONS


@torch.inference_mode()
def answers(m, x, seed):
    check(
        not m.training
        and m.cfg.decoder == "ar"
        and x.ndim == 2
        and x.shape[0] == 1
        and x.size(1) % 32 == 0
        and x.dtype == torch.long,
        "expected a clean AR prefix",
    )
    pages = x.int().reshape(1, -1, 16)
    native, eligible, later, earlier = lookup(
        pages, torch.tensor([pages.size(1)], device=x.device)
    )
    past = m.commit(x)
    prepared, info = linked._read(m, past, seed, "learned")
    check(info["pages"] == native[0, 0].tolist(), "different chronological read")

    # Match the deployed mask-based greedy selection exactly.
    def generate(bundle):
        y = torch.full((1, 1, 32), m.cfg.mask_id, dtype=torch.long, device=x.device)
        for j in range(4):
            h, _, mass = m.denoise(y, y.new_ones((1, 1)), *bundle)
            mask = torch.zeros_like(y, dtype=torch.bool)
            mask[:, :, j] = True
            pred = m.score_slots(h, bundle[2], mask)
            check(
                torch.isfinite(pred).all() and torch.isfinite(mass).all(),
                "nonfinite prediction",
            )
            y[mask] = pred.argmax(-1)
        return y[0, 0, :4].tolist()

    live = generate(prepared)

    def alternative(ids):
        if torch.equal(ids, native):
            return live
        override, _ = linked._read(m, past, seed, "order", ids[0, 0].tolist())
        return generate(override)

    return dict(native=live, later=alternative(later), earlier=alternative(earlier))


def grade(predictions, correct, old=None):
    check(
        set(predictions) == {"native", "later", "earlier"}
        and len(correct) == 4
        and (old is None or (len(old) == 4 and old != correct)),
        "wrong trial",
    )
    return {
        k: dict(exact=int(r == correct), stale=int(old is not None and r == old))
        for k, r in predictions.items()
    }


def probe(m, x, targets, seed):
    pages = x.int().reshape(4, -1, 16)
    paths = lookup(pages, torch.tensor([pages.size(1)], device=x.device))
    result = {}
    for k, name in enumerate(CONDITIONS):
        if k != 2 and not paths[1][k, 0]:
            continue
        proposals = answers(m, x[k : k + 1], seed)
        result[name] = grade(
            proposals, targets[k].tolist(), targets[0].tolist() if k == 2 else None
        )
    return result


@torch.inference_mode()
def language(m, x):
    check(
        x.shape[0] == 1 and x.size(1) % 32 == 0 and x.size(1) > 256,
        "unaligned continuation",
    )
    steps = torch.arange(x.size(1) - 256, x.size(1), 32, device=x.device) // 16
    pages = x.int().view(1, -1, 16)
    native, eligible, later, earlier = lookup(pages, steps)
    changed = int(eligible.sum())
    out = dict(changed=changed, later=[0.0, 0.0], earlier=[0.0, 0.0])
    if not changed:
        return out
    # Only a changed pair requires another answer. Preserve the same 64-token
    # vocabulary projection tiles as the native causal suffix implementation.
    y = x[:, -256:].reshape(1, 8, 32)
    keep = torch.ones((1, 8), device=x.device, dtype=torch.bool)
    prefix, actual, bank, h = prepare(m, x, 256)
    check(torch.equal(actual, native), "different native address")
    left = losses(m, h, bank, y, keep)
    for name, order in (("later", later), ("earlier", earlier)):
        if torch.equal(order, native):
            continue
        _, _, bank, h = prepare(m, x, 256, prefix=prefix, force=order)
        right = losses(m, h, bank, y, keep)
        fixed = (order == actual).all(-1)[0]
        check(
            torch.equal(right[fixed], left[fixed]),
            "a different prediction at fixed addresses",
        )
        out[name] = (left.double() - right.double()).mean((0, 1)).tolist()
    return out


def summarize(rows):
    check(len(rows) == 40, "incomplete revision panel")
    revisions = [row["updated"] for row in rows]
    out = {}
    rng = np.random.default_rng(42)
    draws = rng.integers(20, size=(10000, 2, 20))
    draws[:, 1] += 20
    for field in ("exact", "stale"):
        values = {}
        for name in ("native", "later", "earlier"):
            a = np.array([r[name][field] for r in revisions])
            check(
                a.shape == (40,) and np.isin(a, [0, 1]).all(),
                "invalid paired measurement",
            )
            values[name] = a
        item = {k: int(v.sum()) for k, v in values.items()}
        for name, other in (
            ("later", "native"),
            ("earlier", "native"),
            ("later", "earlier"),
        ):
            margin = (values[name] - values[other]) * (-1 if field == "stale" else 1)
            gain = margin[draws].mean((1, 2))
            item[name + "_over_" + other] = dict(
                gain=float(margin.mean()),
                wins=int((margin > 0).sum()),
                losses=int((margin < 0).sum()),
                interval=np.quantile(gain, [0.025, 0.975]).tolist(),
                english=int(margin[:20].sum()),
                chinese=int(margin[20:].sum()),
            )
        out[field] = item
    return out
