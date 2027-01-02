"""Single-reader CPU capture and a separate inference-free replay."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from endpoint_correction import need, valid
from . import BOUNDARY, archive
from .source import KEYS, prepare


def _load(root, panel):
    import torch
    import boundary_snapshot
    from distant_sums import reader
    from endpoint_correction import score

    identity = panel.header["reader"]

    pin = identity["checkpoint"]
    result = boundary_snapshot.ident("F2", 11778, pin)
    path = root / "results" / result / "step-011778.pt"
    need(path.resolve(strict=True) == path, "redirected checkpoint")
    net, found = reader.load(path, pin, 16384)
    need(
        found == identity
        and not net.training
        and net.cfg.decoder == "ar"
        and sum(p.numel() for p in net.parameters()) == 200693283,
        "changed F2 reader",
    )
    score._check(net, torch.tensor([panel.shifted[0]], dtype=torch.long), False)
    return net


def _recover(folder, panel, receipt, validate, *, complete):
    frames, chain = archive.prefix(folder, panel.header, receipt, complete=complete)
    for i, frame in enumerate(frames):
        panel.check(i, frame, validate)
    return frames, chain


def _continue(folder, panel, receipt, validate, emit, initialize, measure):
    with archive.lease(folder, receipt, writing=True):
        if receipt is None:
            seed = sha256()
            archive.append(folder, seed, 0, panel.header, emit)
            receipt = seed.hexdigest()
        known, chain = _recover(folder, panel, receipt, validate, complete=False)
        start = len(known)
        del known
        if start < 272:
            net = initialize()
            for i in range(start, 272):
                frame = measure(net, *panel.case(i))
                panel.check(i, frame, validate)
                archive.append(folder, chain, i + 1, frame, emit)
            del net
        pin = chain.hexdigest()
        _recover(folder, panel, pin, validate, complete=True)
        return pin


def _bind(root, pilot, endpoint, private, shared, primary, base, arm, step, boundary):
    inputs = tuple(map(Path, (root, pilot, endpoint, shared, primary, base)))
    folder = archive.locations(private, *inputs)
    return folder, prepare(*inputs, arm, step, boundary)


def capture(
    root,
    pilot,
    endpoint,
    private,
    receipt=None,
    *,
    shared,
    primary,
    base,
    arm="F2",
    step=11778,
    boundary=BOUNDARY,
):
    """Create a new directory or extend a complete, independently witnessed prefix."""
    need(receipt is None or valid(receipt), "malformed resume receipt")
    folder, panel = _bind(
        root, pilot, endpoint, private, shared, primary, base, arm, step, boundary
    )
    import torch
    from distant_sums import custody
    from shared_stages import capture as stage

    with torch.inference_mode():
        return _continue(
            folder,
            panel,
            receipt,
            stage.validate,
            custody.emit,
            lambda: _load(Path(root), panel),
            stage.measure,
        )


def _arrays(folder, panel, receipt, validate, include_shared):
    with archive.lease(folder, receipt, writing=False):
        frames, _ = _recover(folder, panel, receipt, validate, complete=True)
    # Preserve the exact single-precision values in an immutable FP64 container.
    losses = {}
    for field in ("native", "pointer_off"):
        data = np.asarray([r[field] for r in frames[16:]], dtype=np.float64)
        need(data.shape == (256, 256), "incomplete target matrix")
        losses[field] = np.frombuffer(data.tobytes(), dtype=np.float64).reshape(data.shape)
    result = (panel.docs, KEYS, losses)
    return result + (panel.shared_keys,) if include_shared else result


def replay(
    root,
    pilot,
    endpoint,
    private,
    receipt,
    *,
    shared,
    primary,
    base,
    arm="F2",
    step=11778,
    boundary=BOUNDARY,
    include_shared=False,
):
    """Verify the full archive and source identities without loading any model."""
    need(valid(receipt) and type(include_shared) is bool, "invalid replay request")
    folder, panel = _bind(
        root, pilot, endpoint, private, shared, primary, base, arm, step, boundary
    )
    from shared_stages.capture import validate

    return _arrays(folder, panel, receipt, validate, include_shared)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for key in ("root", "pilot", "endpoint", "shared", "primary", "base", "private"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--arm", choices=["F2"], required=True)
    p.add_argument("--step", type=int, choices=[11778], required=True)
    p.add_argument("--boundary", choices=[BOUNDARY], required=True)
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
