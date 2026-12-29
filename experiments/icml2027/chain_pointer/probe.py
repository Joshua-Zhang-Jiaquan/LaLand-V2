"""Numerical diagnostics on fixed pairs. All examples are generated in memory."""

import argparse
from pathlib import Path

import torch
from .panel import cases, evaluate
from .receipts import fingerprint, publish
from .fixtures import batch
from .reader import Relay, RetunedContent, likelihood


def learn(model, seed=45400, steps=400, lr=0.04, rows=32, mixture="mixture"):
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    history = {}
    for j in range(steps):
        cases = batch(seed + j, mixture, rows=rows)
        pred = model(cases.pair)
        prob = likelihood(pred, cases.pair, cases.gold)
        nll = -prob.clamp_min(1e-20).log().mean()
        opt.zero_grad(set_to_none=True)
        nll.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if j in (0, 49, 99, 199, steps - 1):
            history[str(j + 1)] = round(float(nll.detach()), 7)
    return history


def replica(index, weights=None):
    from content_reader import FrozenReader, KERNEL_SHA256

    train_seed = 60200 + index * 2000
    eval_seed = 902700 + index * 100
    streams = cases(eval_seed, 256)
    models = {}
    frozen = FrozenReader()
    models["prior_741"] = dict(kernel_sha256=KERNEL_SHA256, **evaluate(frozen, streams))
    for name, model, lr in (
        ("conv_old_lr", RetunedContent(), 0.003),
        ("conv", RetunedContent(), 0.04),
        ("direct", Relay(second=False), 0.04),
        ("monotone", Relay(monotone=True), 0.04),
        ("relay", Relay(), 0.04),
    ):
        history = learn(model, seed=train_seed, lr=lr)
        models[name] = dict(
            train_nll=history,
            parameters=sum(p.numel() for p in model.parameters()),
            lr=lr,
            weights_sha256=fingerprint(model),
            **evaluate(model, streams),
        )
        rec = models[name]["cases"]
        print(
            index,
            name,
            *(
                f"{k}={rec[k]['exact']}"
                for k in ("direct", "near", "update", "chain", "dual", "missing")
            ),
            flush=True,
        )
        if name == "relay":
            if index == 0 and weights is not None:
                publish(weights, {k: v.detach().tolist() for k, v in model.state_dict().items()})
            models["no_age"] = evaluate(model, streams, no_age=True)
            models["one_pass"] = evaluate(model, streams, no_relay=True)
    return dict(
        scope="synthetic selected-pair reader only",
        train_seed=train_seed,
        eval_seed=eval_seed,
        steps=400,
        batch=32,
        rows=256,
        torch=str(torch.__version__),
        models=models,
    )


def main():
    if not __debug__:
        raise RuntimeError("validation requires Python assertions")
    torch.set_num_threads(1)
    if torch.empty(()).device.type != "cpu":
        raise RuntimeError("CPU only")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--replica", type=int, required=True, choices=(0, 1, 2))
    parser.add_argument("--weights", type=Path, help="optional synthetic replica 0 export")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    if args.weights is not None and (
        args.replica != 0 or args.weights.exists() or args.weights == args.out
    ):
        parser.error("use a separate new file and replica 0 for weight export")
    receipt = replica(args.replica, args.weights)
    publish(args.out, receipt)


if __name__ == "__main__":
    main()
