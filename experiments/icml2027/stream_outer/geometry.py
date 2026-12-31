"""Guard the registered dimensions separately from the generated CPU fixture."""

from stream_geometry.audit import audit


def check(size, width, segment, group, tile):
    """Accept only multi-group rows in the cycle-four study."""
    if any(type(v) is not int for v in (width, segment, group, tile)):
        raise ValueError("expected integer dimensions")
    if size == "tiny":
        if width not in (256, 288) or (segment, group) != (64, 2) or tile not in (13, 256):
            raise ValueError("unexpected generated fixture")
        return
    if size != "200m":
        raise ValueError("cycle four requires the 200m geometry")
    spec = audit(width, segment, group, tile, size)
    if not spec["cycle_four_default_shape"] or not spec["outer_checkpoint"]:
        raise ValueError("expected a cycle-four row beyond one 65,536-position group")
