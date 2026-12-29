"""Compare one synthetic repair with frozen Relay controls on clean selected pairs."""

import argparse
from pathlib import Path

import torch

from chain_pointer.receipts import STATE, fingerprint, publish
from .fit import fit
from .panel import measure, paired


def run(index, weights=None):
    seed = 355000 + 2000 * index
    evaluation = 9804000 + 2000 * index
    net, curve = fit(seed)
    cases = paired(evaluation, 256)
    parameters = {k: p.detach().tolist() for k, p in net.named_parameters() if p.requires_grad}
    assert fingerprint(net.source) == STATE
    if weights is not None:
        publish(weights, parameters)
    details = {}
    for key, m, flags in (
        ("prior", net.source, {}),
        ("prior_first", net.source, dict(first=True)),
        ("prior_no_age", net.source, dict(no_age=True)),
        ("prior_no_relay", net.source, dict(no_relay=True)),
        ("paired", net, {}),
        ("no_age", net, dict(no_age=True)),
        ("no_rank", net, dict(no_rank=True)),
        ("no_relay", net, dict(no_relay=True)),
        ("no_unique", net, dict(no_unique=True)),
        ("no_projection", net, dict(no_projection=True)),
    ):
        details[key] = measure(m, cases, **flags)
        r = details[key]["cases"]
        print(
            index,
            key,
            *(
                name + "=" + str(r[name]["exact"])
                for name in ("tail", "competing", "nested", "update", "chain", "near")
            ),
            flush=True,
        )
    return dict(
        train_seed=seed,
        eval_seed=evaluation,
        torch=str(torch.__version__),
        rows=256,
        steps=400,
        batch=32,
        scope="synthetic fixed-pair only",
        base_sha256=STATE,
        model_sha256=fingerprint(net),
        trainable=sum(p.numel() for p in net.parameters() if p.requires_grad),
        nll=curve,
        models=details,
    )


def main():
    if not __debug__:
        raise RuntimeError("checks require assertions")
    torch.set_num_threads(1)
    if torch.empty(()).device.type != "cpu":
        raise RuntimeError("CPU only")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replica", type=int, choices=(0, 1, 2), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--weights", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    if args.weights is not None and (
        args.replica or args.weights.exists() or args.weights == args.out
    ):
        parser.error("use a separate new output and replica 0")
    result = run(args.replica, args.weights)
    publish(args.out, result)


if __name__ == "__main__":
    main()
