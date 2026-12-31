"""Arithmetic range for the three multi-group 200m widths. No model or data."""

import json


def estimate(width):
    if type(width) is not int or width not in (131072, 262144, 524288):
        raise ValueError("expected a multi-group width")
    # Sixteen short answers per linked row fit into 1..16 different segments.
    # A segment with any answers needs just one tile. A plain one needs 16.
    cuts = width // 4096
    calls = 12 * (width // 256) + 4 * cuts
    saved = [4 * (cuts - 16), 4 * (cuts - 1)]
    return dict(
        positions=width,
        segments=cuts,
        rows=16,
        table_derivatives=calls,
        skipped=saved,
        max_fraction=saved[1] / calls,
        max_fp32_result_bytes=saved[1] * 248320 * 256 * 4,
        max_bf16_result_bytes=saved[1] * 248070 * 256 * 2,
    )


if __name__ == "__main__":
    print(json.dumps([estimate(width) for width in (131072, 262144, 524288)], indent=2))
