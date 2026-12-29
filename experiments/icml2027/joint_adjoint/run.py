"""Fixed synthetic checks with one JSON summary per experiment, on stdout only."""

import argparse
import json

import torch

from .operator import compare, dimensions
from .positive import POLICIES, stress


def correction():
    return dict(
        independent_reference="FP64 sequential omission of promoted writes, preserving decay",
        probe="one final read, BF16-quantized inputs, FP32 derivatives, 32 local slots",
        seed=341,
        known_native_failure="surviving FP32 gate subtraction can reverse the sign of query mass",
        scope="native and experimental adjoints compared byte-for-byte before reference errors",
        anchor="S17 and S21-S33 use additive surviving memory. No learned gate history exists.",
        observed_screen_effect="unknown. A stress case gives no observed training incidence.",
        qualifier="extra multi-cut CPU fixtures. These are outside the H100 receipt.",
        probes=[
            stress(case, mode)
            for mode in POLICIES
            for case in ("initial", "adversarial")
            + (("decay", "contrast") if mode == "gated" else ())
        ],
    )


def archive():
    return dict(
        accounting="operator backward visible fresh tensor storage. No allocator or hardware measurement.",
        native_logical_prefix_zeros=[dimensions(n) for n in (16384, 65536, 131072, 262144, 524288)],
        pairwise_against_native=[
            dict(
                dtype=str(dtype),
                style=style,
                cuts=9,
                batch=2,
                heads=2,
                dim=64,
                pages=4,
                **compare(style=style, dtype=dtype, dim=64),
            )
            for dtype in (torch.float32, torch.bfloat16)
            for style in ("uniform", "ragged", "repeated", "tied", "zero", "invalid")
        ],
        profiles=[
            dict(
                dtype=str(torch.bfloat16),
                style="uniform",
                cuts=cuts,
                pages=pages,
                dim=dim,
                batch=1,
                heads=2,
                positions=cuts * pages * 16,
                **compare(cuts=cuts, pages=pages, dim=dim, batch=1, profile=True),
            )
            for cuts, pages, dim in (
                (16, 256, 8),
                (16, 16, 64),
                (32, 8, 64),
                (64, 4, 64),
                (128, 2, 64),
            )
        ],
    )


def replay():
    from .model import qualify

    return dict(
        scope="CPU synthetic reduced single rank, two sequential streams per update. No all-reduce.",
        checked="row inputs, routes, mass, noise, loss, raw and clipped gradients, optimizer and model state, RNG",
        baseline="native update 2 after a nonempty optimizer step",
        alternatives="restore update 1 for native, K/V only, joint, traced native and traced joint",
        cases=[
            qualify("additive", torch.bfloat16, blocks=11, group=2, segment=64),
            *(
                qualify(arm, dtype)
                for arm in ("lexical", "indexed")
                for dtype in (torch.float32, torch.bfloat16)
            ),
            qualify("indexed", torch.bfloat16, blocks=17, group=16),
            qualify("additive", torch.bfloat16, blocks=11, group=2, segment=64, fixed=True),
            qualify("indexed", torch.bfloat16, blocks=11, group=2, segment=64, fixed=True),
        ],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = {"archive": archive, "correction": correction, "replay": replay}
    parser.add_argument("experiment", choices=options)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("assertions are required")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if torch.get_default_device().type != "cpu":
        raise RuntimeError("CPU default device required")
    result = dict(
        torch_version=str(torch.__version__),
        mode=args.experiment,
        device="cpu",
        threads=1,
        training_authorized=False,
        hardware_qualified=False,
        **options[args.experiment](),
    )
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
