"""Trace one fixed setting in an isolated CPU process and validate prior anchors."""

from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
from pathlib import Path
import json
import os
import sys

import torch

from data import check
from row_replay import worker as backend
from . import trace, predicted

HERE = Path(__file__).resolve().parent
DESIGN = "7cac1c754de157eebaabd310a07ee37143bd1cf636cce0c069d701223aed2d45"
ANCHOR = "43338cb5e7eb2419544ad54b2a4f573b67f9398a8a53c92465467a3c1a447f31"
SETTINGS = tuple((d, s, n) for n, d, s in product(trace.COUNTS, trace.DECODERS, trace.SCHEDULES))


def anchors():
    raw = (HERE.parent / "selective_replay/evidence.json").read_bytes()
    check(sha256(raw).hexdigest() == ANCHOR, "altered prior")
    return json.loads(raw)["metadata"]


def identity():
    check(
        __debug__
        and torch.get_default_device().type == "cpu"
        and not torch.cuda.is_initialized()
        and torch.get_num_threads() == 1
        and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        and all(
            os.environ.get(k) == "1"
            for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
        )
        and sha256((HERE / "DESIGN.md").read_bytes()).hexdigest() == DESIGN
        and len(SETTINGS) == 24,
        "unexpected scope",
    )
    anchors()
    return dict(
        version="row-retention-v1",
        generated=True,
        device="cpu",
        hardware_qualified=False,
        design=DESIGN,
        anchor=ANCHOR,
        backend=backend.identity(),
    )


def verify_counts(result):
    d, s, n = (result[k] for k in ("decoder", "schedule", "segments"))
    observed = {**result, **result["carry"]}
    expected = predicted.expect(d, n, s)
    check(
        set(expected)
        == {
            "forward_matrix_flops",
            "backward_matrix_flops",
            "matrix_flops",
            "forward_casts",
            "replay_casts",
            "forward_tiles",
            "replay_tiles",
            "kv_bytes",
            "raw_bytes",
            "index_bytes",
        },
        "bad predictions",
    )
    for k, v in expected.items():
        check(
            type(v) is int and type(observed[k]) is int and v == observed[k],
            f"count mismatch for {k}, observed {observed[k]} and expected {v}",
        )
    return result


def verify_anchor(result):
    d, s = result["decoder"], result["schedule"]
    check(result["segments"] == 1, "fresh segment required")
    previous = anchors()[d][s]
    for key in result.keys() & previous.keys():
        check(result[key] == previous[key], f"fresh anchor mismatch for {key}")
    check(
        result["forward_tiles"] == len(previous["forward_projection_tiles"])
        and result["replay_tiles"] == len(previous["replay_projection_tiles"]),
        "incorrect anchor tile count",
    )


def main():
    parser = ArgumentParser(allow_abbrev=False)
    parser.add_argument("--identity", action="store_true")
    parser.add_argument("--expected")
    parser.add_argument("--setting", type=int, choices=range(len(SETTINGS)))
    args = parser.parse_args()
    source = identity()
    pin = backend.digest(backend.encode(source))
    if args.identity:
        check(args.setting is args.expected is None, "identity only")
        print(pin)
        return
    check(pin == args.expected and args.setting is not None, "wrong source or setting")
    result = trace.sample(*SETTINGS[args.setting])
    if args.setting < 8:
        verify_anchor(result)
    verify_counts(result)
    check(identity() == source, "changed code")
    data = dict(source=source, setting=args.setting, result=result)
    sys.stdout.buffer.write(backend.encode(data))


if __name__ == "__main__":
    main()
