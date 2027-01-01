"""Conservative scope. Logical casts for the registered flat geometry, no GPU estimates."""

from math import ceil


def geometry(width, *, tiny=False):
    if (
        type(tiny) is not bool
        or type(width) is not int
        or width not in ((256, 288) if tiny else (131072, 262144, 524288))
    ):
        raise ValueError("unexpected geometry")
    if tiny:
        d, kv, n, segment, rows = 32, 16, (64,) * 4, 64, 4
    else:
        d, kv, n, segment, rows = 640, 128, (2048,) * 20 + (1856,) * 8, 4096, 2
    qkv, out = d * (d + 2 * kv), d * d
    elements = sum(qkv + out + 3 * d * f for f in n)
    masters = len(n) * 4
    cuts = ceil(width / segment)
    native = rows * cuts * 2
    return dict(
        width=width,
        rows=rows,
        segments=cuts,
        masters=masters,
        elements=elements,
        baseline_casts=native * masters,
        cache_casts=rows * masters,
        retained_payload_bytes=2 * elements,
        omitted_master_read_bytes=4 * elements * (native - rows),
        omitted_cast_write_bytes=2 * elements * (native - rows),
        fp32_derivatives=rows * cuts * masters,
    )


def check_model(cfg, tiny):
    """Use the model preset. No layer instantiation for the 200M check."""
    inventory = geometry(256 if tiny else 131072, tiny=tiny)
    # Checking the total alone would miss several changed layer assignments.
    reference = (32, 4, 2, 2, 2, 64, 64) if tiny else (640, 10, 2, 20, 8, 2048, 1856)
    actual = (
        cfg.d_model,
        cfg.n_heads,
        cfg.kv_heads,
        cfg.encoder_layers,
        cfg.denoiser_layers,
        cfg.ffn,
        cfg.body_ffn,
    )
    if any(type(x) is not int for x in actual) or actual != reference:
        raise ValueError("unexpected projection layout")
    d, kv = cfg.d_model, cfg.kv_heads * cfg.dh
    hidden = cfg.ffn * cfg.encoder_layers + cfg.body_ffn * cfg.denoiser_layers
    layers = cfg.encoder_layers + cfg.denoiser_layers
    expected = layers * 2 * d * (d + kv) + 3 * d * hidden
    if (
        cfg.hierarchy
        or cfg.decoder != "ar"
        or layers * 4 != inventory["masters"]
        or expected != inventory["elements"]
    ):
        raise ValueError("changed decoder dimensions")
    return inventory


if __name__ == "__main__":
    for width in (131072, 262144, 524288):
        q = geometry(width)
        print(
            f"| {width:,} | {q['segments']} | {q['baseline_casts']:,} | "
            f"{q['cache_casts']:,} | {q['fp32_derivatives']:,} | "
            f"{q['omitted_master_read_bytes']/2**30:.3f} | "
            f"{q['omitted_cast_write_bytes']/2**30:.3f} |"
        )
