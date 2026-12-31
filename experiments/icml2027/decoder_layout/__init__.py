"""Opt-in segment-local layouts for the cycle-four causal decoder."""


def traffic(arm, width):
    """Logical forward byte counts for one 200M rank processing two streamed rows."""
    if (
        arm not in ("F1", "F2", "H1", "H2")
        or type(width) is not int
        or width not in (65536, 131072, 262144, 524288)
    ):
        raise ValueError("expected a long cycle-four training configuration")
    cells = 2 * width // 4096
    layers = 28 if arm.startswith("F") else 8
    # [1, 128, 1, 5 * 32, 48 + 32] for the bool mask. Two heads for scores.
    mask = 128 * 5 * 32 * 80
    scores = 2 * mask * 4
    return dict(
        segments=cells,
        layers=layers,
        joint_mask_bytes_per_segment=mask,
        score_bytes_per_layer=scores,
        forward_fills_removed=cells * layers,
        forward_intermediate_bytes_removed=2 * scores * cells * layers,
    )
