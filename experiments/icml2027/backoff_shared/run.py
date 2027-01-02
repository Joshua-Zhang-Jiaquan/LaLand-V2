"""Replay an authenticated CPU archive without loading or running any network."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from confirmation_training.binding import bind

from . import ARMS, PARENT, parent, require, header
from .analysis import evaluate


def encode(value):
    return json.dumps(value, indent=2, allow_nan=False, sort_keys=True) + "\n"


def observe(frozen, old, **paths):
    """Observe grade inputs through a private function copy. No change to module globals."""
    seen = []

    def grade(meta, tokens, raw, qwen):
        out = frozen.grade(meta, tokens, raw, qwen)
        seen.append((meta, tokens, raw["native"], qwen))
        return out

    source = old["readers"]
    recovered = bind(frozen.evaluate, grade=grade)(
        **paths, step=11778,
        boundaries=[source[k]["header"]["boundary"] for k in ARMS],
        receipts=[source[k]["receipt"] for k in ARMS],
    )
    require(len(seen) == 5 and recovered == old
            and sha256(encode(recovered).encode()).hexdigest() == PARENT,
            "shared_stages all-reader replay changed")
    # First call rechecks F2 at 9,728. Only the next four are final students.
    meta, tokens, _, reference = seen[0]
    native = {}
    for name, (other, x, ce, qwen) in zip(ARMS, seen[1:], strict=True):
        require(other == meta and np.array_equal(x, tokens) and np.array_equal(qwen, reference),
                "changed common panel")
        native[name] = ce
    return meta, tokens, dict(native, Qwen=reference)


def run(*, pilot, primary, base_dir, archive, overlay):
    old = parent()
    # The historical validators use Torch to reconcile archived FP32 means.
    # No model root, compute callback, write flag or unpinned receipt is supplied.
    import torch
    from shared_stages import paired

    torch.set_num_threads(1)
    inputs = observe(paired, old, pilot=pilot, primary=primary, base_dir=base_dir,
                     archive=archive, overlay=overlay)
    return dict(**header(old), **evaluate(*inputs, old))


if __name__ == "__main__":
    parser = ArgumentParser(allow_abbrev=False)
    for name in ("pilot", "primary", "base-dir", "archive", "overlay"):
        parser.add_argument("--"+name, type=Path, required=True)
    print(encode(run(**vars(parser.parse_args()))), end="")
