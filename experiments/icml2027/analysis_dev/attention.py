"""Audit the first four masked positions of frozen development probes on CPU.

Read masses describe the available attention weights. Decoder interventions
measure causal changes to the loss. Neither is an end-to-end retrieval result.
"""

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from data import sha, save, check
from evaluate import probe, panel
from evaluation import diagnose, interventions as iv
from model import gq, phi, LaLaLanD


def weights(anchor, bank):
    """Reconstruct the 80-slot plus linear partition from the frozen layer."""
    q, local, _, scale = anchor
    state, hist, _, valid, n = bank
    check(
        tuple(q.shape[:2]) == (1, 1) and hist.shape[-2] == 48 and q.size(-2) == 32,
        "one pilot block required",
    )
    with torch.autocast(q.device.type, enabled=False):
        g = gq(q.float(), hist.size(2))
        key = torch.cat([hist, local], -2).float()
        mask = F.pad(valid, (0, 32), value=True)
        logits = (g @ key.transpose(-1, -2) / math.sqrt(g.size(-1))).masked_fill(
            ~mask[:, :, None, None, :], -torch.inf
        )
        count = (phi(g) @ state[:, :, :, :, -1:]).clamp_min(1.0e-12)
        linear = (count.log() + gq(scale.float(), hist.size(2))).masked_fill(
            n[:, :, None, None, None] == 0, -torch.inf
        )
        p = torch.cat((logits, linear), -1).softmax(-1).reshape(*q.shape[:-1], 81)
        check(bool(torch.isfinite(p).all()), "nonfinite attention")
        return p[0, 0]


def attribution(weights):
    # The first forced page is the second slot after recency. The other
    # distant slot is the same companion for oracle and wrong interventions.
    a = weights[:, :4].mean((0, 1))
    return dict(
        recent=float(a[:16].sum()),
        forced_key=float(a[16:24].sum()),
        forced_answer=float(a[24:28].sum()),
        forced_padding=float(a[28:32].sum()),
        companion=float(a[32:48].sum()),
        local=float(a[48:80].sum()),
        background=float(a[80]),
    )


def off(bank):
    state, k, v, valid, n = bank
    return tuple(torch.zeros_like(t) for t in (state, k, v, valid, n))


@torch.inference_mode()
def inspect_trial(model, doc, d, j):
    inputs, targets, pos = probe(doc, 16384, j, 4200 + d * 100 + j)
    x = torch.as_tensor(inputs[0].astype("int64"))[None]
    target = torch.as_tensor(targets[0].astype("int64"))
    state = model.commit(x)
    rot, plan, bank, pair, _, _ = iv.prepared(model, state)
    pages = iv.page_sets(pair, x.numel() // 16, pos // 16, 59000 + d * 20 + j)
    noisy = x.new_full((1, 1, 32), model.cfg.mask_id)
    t = x.new_full((1, 1), 4)

    def score(mem, context, trace):
        layers = []

        def visit(layer, args, out):
            p = weights(out[1], mem)
            torch.testing.assert_close(p[:, :, 80].mean(), out[2].float(), rtol=3e-5, atol=1e-6)
            layers.append(attribution(p))

        handles = [layer.register_forward_hook(visit) for layer in model.body] if trace else []
        try:
            h, _, _ = model.denoise(noisy, t, rot, context, mem)
            z = model.logits(h[0, 0, :4])
            ce = F.cross_entropy(z, target, reduction="none")
            check(bool(torch.isfinite(ce).all()), "nonfinite target score")
            return dict(nll=float(ce.mean()), first=float(ce[0]), layers=layers)
        finally:
            for hook in handles:
                hook.remove()

    blank = model.bos.view(1, 1, 1, -1) + model.slot
    blank = blank + model.plan_out(torch.zeros_like(blank))
    result = dict(
        learned=score(bank, plan, False),
        l_off=score(off(bank), plan, False),
        all_off=score(off(bank), blank, False),
    )
    for name in ("oracle", "wrong"):
        result[name] = score(iv.read_bank(state, pages[name], name), plan, True)
    return result


def summarize(rows):
    order = [(d, j) for d in range(2) for j in range(20)]
    check(set(rows) == set(order), "all 40 development documents required")
    rng = np.random.default_rng(142)
    draws = rng.integers(0, 20, (2, 10000, 20)) + np.array([0, 20])[:, None, None]

    def paired(a, b):
        delta = np.array([rows[i][a]["nll"] - rows[i][b]["nll"] for i in order])
        return dict(
            mean=float(delta.mean()),
            ci95=np.quantile(delta[draws].mean((0, 2)), [0.025, 0.975]).tolist(),
        )

    summary = {}
    for name in ("learned", "oracle", "wrong", "l_off", "all_off"):
        obs = [rows[i][name] for i in order]
        means = {k: float(np.mean([x[k] for x in obs])) for k in ("nll", "first")}
        if name in ("oracle", "wrong"):
            means["layers"] = [
                {k: float(np.mean([x["layers"][j][k] for x in obs])) for k in layer}
                for j, layer in enumerate(obs[0]["layers"])
            ]
        summary[name] = means
    contrasts = {
        a + "_minus_" + b: paired(a, b)
        for a, b in [
            ("wrong", "oracle"),
            ("learned", "oracle"),
            ("l_off", "learned"),
            ("all_off", "learned"),
        ]
    }
    return dict(
        means=summary,
        contrasts=contrasts,
        documents=40,
        draws=10000,
        seed=142,
        span=16384,
        split="development",
        precision="CPU BF16",
        torch=str(torch.__version__),
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--checkpoint", type=Path, required=True)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    cfg, meta, digest = diagnose.receipt(args.checkpoint, args.data)
    check(sha(args.checkpoint) == digest, "bad payload")
    raw = torch.load(args.checkpoint, mmap=True, map_location="cpu", weights_only=True)
    check(raw["meta"] == meta, "metadata")
    model = LaLaLanD(cfg).eval()
    model.load_state_dict(raw["model"])
    del raw
    dev = panel(args.data)
    rows = {}
    for j in range(20):
        for d in range(2):
            with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
                item = inspect_trial(model, dev[d, j], d, j)
            rows[d, j] = item
            save(args.out / f"{d}-{j}.json", item)
        print("completed", 2 * (j + 1), flush=True)
    report = summarize(rows)
    report.update(
        checkpoint=digest,
        step=meta["step"],
        arm=meta["arm"],
        code=sha(__file__),
        evaluator=diagnose.evaluator_identity(),
        panel=diagnose.PANEL,
    )
    save(args.out / "attribution.json", report)


if __name__ == "__main__":
    main()
