"""Private terminal one-read observations on the fixed ordinary development panel."""

import argparse
from array import array
from hashlib import sha256
from math import isfinite
from pathlib import Path

from endpoint_correction import need, valid
from ordinary_terms import archive

from .source import KEYS, prepare

FILES = ("bind.json",) + tuple(f"doc-{i:03}.json" for i in range(256))


def _load(root, identity):
    import boundary_snapshot
    from first_read import capture, score

    name = boundary_snapshot.ident(identity["arm"], 11778, identity["checkpoint"])
    path = root / "results" / name / "step-011778.pt"
    need(path.resolve(strict=True) == path, "redirected checkpoint")
    net = capture._load(root, identity)
    if identity["arm"] == "F2":
        net = score.as_single(net)
    need(
        score._check(net, 1) == ("F", "200m") and net.cfg.decoder == "ar"
        and net.cfg.copy_dim > 0 and sum(p.numel() for p in net.parameters()) == 200693283,
        "unexpected one-read model",
    )
    return net


def _measure(net, seq):
    import torch
    from evaluation import development
    from shared_overlay.capture import Terms

    need(len(seq) == 4096, "wrong crop")
    x = torch.tensor([seq], dtype=torch.long)
    calls = []
    hook = net.refiner.query.register_forward_hook(
        lambda _layer, _args, out: calls.append(tuple(out.shape[:3]))
    )
    try:
        with torch.inference_mode(), Terms() as trace, torch.autocast(
            "cpu", dtype=torch.bfloat16, cache_enabled=False
        ):
            row = development.score_suffix(net, x, head_off=False)[0]
    finally:
        hook.remove()
    return _observed(seq, row, calls, trace.rows)


def _observed(seq, row, calls, rows):
    # Terms.finish expects a second, pointer-off stream. Here only the four
    # original 64-label projections for the deployed pointer are requested.
    need(
        calls == [(1, 8, 32)] and "head_off_nll" not in row and len(rows) == 4
        and all(y.shape == ce.shape == (64,) for y, ce in rows),
        "expected one predictive query and four native CE tiles",
    )
    labels, terms = ([v for tile in col for v in tile.tolist()] for col in zip(*rows, strict=True))
    need(labels == seq[-256:], "wrong CE label order")
    return dict(mean=row["nll"], native=terms)


def _mean(values):
    import torch

    return torch.tensor(values, dtype=torch.float32, device="cpu").mean().item()


def _validate(panel, i, row, reduce):
    need(
        type(row) is dict and row.keys() == {"key", "native", "mean"}
        and row["key"] == panel.tags[i] and type(row["mean"]) is float
        and row["mean"] == panel.means[i],
        "wrong observation or archived FP32 mean",
    )
    v = row["native"]
    need(
        type(v) is list and len(v) == 256
        and all(type(x) is float and isfinite(x) and x >= 0 for x in v)
        and array("f", v).tolist() == v and reduce(v) == row["mean"],
        "invalid or unaligned FP32 terms",
    )


def _recover(folder, panel, receipt, reduce, *, complete):
    from confirmation_training.binding import bind

    rows, chain = bind(archive.prefix, FILES=FILES)(folder, panel.header, receipt, complete=complete)
    for i, row in enumerate(rows):
        _validate(panel, i, row, reduce)
    return rows, chain


def _continue(folder, panel, receipt, reduce, emit, initialize, measure):
    from confirmation_training.binding import bind

    # Shared controls are already authenticated by ordinary_terms.replay.
    # Keep the original durable append and recovery with just a new file roster.
    append = bind(archive.append, FILES=FILES)
    with archive.lease(folder, receipt, writing=True):
        if receipt is None:
            chain = sha256()
            append(folder, chain, 0, panel.header, emit)
            receipt = chain.hexdigest()
        rows, chain = _recover(folder, panel, receipt, reduce, complete=False)
        start = len(rows)
        del rows
        if start < 256:
            net = initialize()
            for i in range(start, 256):
                row = dict(key=panel.tags[i], **measure(net, panel.docs[i, -4096:].tolist()))
                _validate(panel, i, row, reduce)
                append(folder, chain, i + 1, row, emit)
            del net
        pin = chain.hexdigest()
        _recover(folder, panel, pin, reduce, complete=True)
        return pin


def _bind(root, pilot, endpoint, private, one, ordinary, shared, primary, base, arm, ordinary_receipt):
    inputs = tuple(map(Path, (root, pilot, endpoint, one, ordinary, shared, primary, base)))
    folder = archive.locations(private, *inputs)
    return folder, prepare(*inputs, arm, ordinary_receipt)


def capture(root, pilot, endpoint, private, receipt=None, *, arm, one, ordinary,
            ordinary_receipt, shared, primary, base):
    """Create a new one-arm archive or resume from an externally witnessed complete prefix."""
    need(receipt is None or valid(receipt), "invalid prefix receipt")
    folder, panel = _bind(root, pilot, endpoint, private, one, ordinary, shared, primary,
                          base, arm, ordinary_receipt)
    from distant_sums import custody

    return _continue(folder, panel, receipt, _mean, custody.emit,
                     lambda: _load(Path(root), panel.header["reader"]), _measure)


def replay(root, pilot, endpoint, private, receipt, *, arm, one, ordinary,
           ordinary_receipt, shared, primary, base):
    """Return immutable aligned sources and NLL matrices without inference or writes."""
    need(valid(receipt), "replay requires the complete external receipt")
    folder, panel = _bind(root, pilot, endpoint, private, one, ordinary, shared, primary,
                          base, arm, ordinary_receipt)
    with archive.lease(folder, receipt, writing=False):
        rows, _ = _recover(folder, panel, receipt, _mean, complete=True)
    import numpy as np

    data = np.asarray([r["native"] for r in rows], dtype=np.float64)
    single = np.frombuffer(data.tobytes(), dtype=np.float64).reshape(256, 256)
    return panel.docs, KEYS, {"native": single, "f2_native": panel.native}, panel.common


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for key in ("root", "pilot", "endpoint", "one", "ordinary", "shared", "primary", "base", "private"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--arm", required=True, choices=("F1", "F2"))
    p.add_argument("--ordinary-receipt", required=True)
    p.add_argument("--receipt")
    p.add_argument("--replay", action="store_true")
    options = vars(p.parse_args(argv))
    if options.pop("replay"):
        if not valid(options["receipt"]):
            p.error("replay requires the complete external receipt")
        replay(**options)
        pin = options["receipt"]
    else:
        pin = capture(**options)
    print(pin, flush=True)


if __name__ == "__main__":
    main()
