"""Generated, CPU-only tile sensitivity study. No training entry point."""

from state_empty.bounds import estimate
from stream_geometry.audit import VOCAB, audit

WIDTH, SEGMENT, GROUP = 1056, 512, 2
TILES = (128, 256, 512)
ARMS = ("D2", "P2")


def production(width, tile):
    """Count calls in one hypothetical state_empty update, assuming one replay."""
    if type(tile) is not int or tile not in (256, 512):
        raise ValueError("expected a 256 or 512 target production tile")
    ref = estimate(width)
    geometry = audit(width, 4096, 16, tile, "200m")
    ordinary = 12 * (width // tile)
    sparse = 4 * ref["segments"]
    if (
        geometry["cuts"] != ref["segments"]
        or VOCAB != 248070
        or geometry["projections"]["ordinary"]["forward_calls_including_empty"] * 12 != ordinary
        or geometry["projections"]["sparse_example"]["forward_calls_including_empty"] * 4 != sparse
    ):
        raise ValueError("unexpected production dimensions")
    return dict(
        forward=ordinary + sparse,
        replay=ordinary + sparse,
        derivatives=[ordinary + 4, ordinary + 64],
        saved_per_pass=ref["table_derivatives"] - ordinary - sparse,
        bf16_logit_bytes=tile * VOCAB * 2,
        fp32_logit_bytes=tile * VOCAB * 4,
    )
