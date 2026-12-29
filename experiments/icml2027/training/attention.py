"""Fused SDPA work on rectangular and causal grouped-query attention tiles."""

from data import check


def attention_work(q, k, v, backward=False, mask="rectangle"):
    """Logical score/value products and the unmasked rectangle for transparency.

    Tensor shapes are batch, heads, positions, width. No mask tensors are read.
    """
    b, h, n, d = q
    bk, hk, m, dk = k
    bv, hv, mv, dv = v
    check(b == bk == bv and hk == hv and h % hk == 0 and d == dk and m == mv, "attention shape")
    check(mask in ("rectangle", "lower_right", "upper_left"), "attention mask")
    pairs = n * m
    if mask != "rectangle":
        short = min(n, m)
        triangle = short * (short + 1) // 2
        pairs = triangle + short * (max(n - m, 0) if mask == "upper_left" else max(m - n, 0))
    pairs *= b * h
    rows = b * h * n
    # Fused backward also reconstructs QK before propagating through both products.
    per_pair = 2 * ((3 * d + 2 * dv) if backward else (d + dv))
    matrix = pairs * per_pair
    rectangle = b * h * n * m * per_pair
    if backward:
        scalar = 5 * pairs + rows * (2 * dv - 1) + b * (h - hk) * m * (d + dv)
    else:
        scalar = max(0, 4 * pairs - rows)
    return matrix, scalar, pairs, 0, rectangle, rectangle - matrix


def fused_work(func, name, args, kw):
    """Identify fused backend layouts. Leave ragged variants explicitly uncovered."""
    if not name.startswith(("_scaled_dot_product_", "_efficient_attention_", "_flash_attention_")):
        return None
    if "attention" not in name or "math" in name:
        return None
    params = {a.name: v for a, v in zip(func._schema.arguments, args)}
    params.update(kw)
    q, k, v = [params.get(t) for t in ("query", "key", "value")]
    if any(x is None or x.ndim != 4 for x in (q, k, v)):
        return None
    if any(
        params.get(field) is not None
        for field in (
            "seqlen_k",
            "seqused_k",
            "window_size",
            "window_size_left",
            "window_size_right",
        )
    ):
        return None
    query, key, value = q.shape, k.shape, v.shape
    if name.startswith("_efficient_attention_") or (
        name.startswith("_flash_attention_")
        and query[1] == params.get("max_q")
        and key[1] == params.get("max_k")
    ):
        query, key, value = [(b, h, n, d) for b, n, h, d in (query, key, value)]
    mask = "rectangle"
    if params.get("custom_mask_type") == 2:
        mask = "lower_right"
    elif params.get("custom_mask_type") == 1:
        mask = "upper_left"
    elif params.get("is_causal", False):
        mask = "lower_right" if "flash" in name and "for_cpu" not in name else "upper_left"
    counts = attention_work(query, key, value, "backward" in name, mask)
    return counts, mask, str(q.dtype).removeprefix("torch.")
