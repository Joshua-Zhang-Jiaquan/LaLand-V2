"""Shared F2 inference weights. Geometry is available without importing PyTorch."""

__all__ = ["account", "prepared"]


def account(size, emissions):
    """Static tensor bytes and selected conversion counts for this F2 geometry."""
    if (type(emissions) is not int or emissions < 0
            or type(size) is not str or size not in ("tiny", "200m")):
        raise ValueError("expected an F2 size and nonnegative emission count")
    if size == "tiny":
        d, h, e, vocab, text, router = 32, 16, 16, 100, 96, 16
        layers = (64,)*4
    else:
        d, h, e, vocab, text, router = 640, 128, 256, 248320, 248070, 128
        layers = (2048,)*20 + (1856,)*8
    w = d//4
    body = sum(d*(2*d + 2*h + 3*f) for f in layers)
    # q, gate, reliability and 33 shift channels. Pointer k runs at block prepare.
    emission_head = 64*d + 35*(d+1)
    converted = dict(
        table=vocab*e, projection=d*e, body=body,
        writer_plan_router=7*d*h + 2*d*d + 2*d*router,
        refiner=2*d*w + 3*h*w + 11*w*w + h*h + 3*w,
        aligned_head=emission_head + 64*h,
    )
    bf16 = sum(converted.values())
    # Main slots, BOS, time, RMS/gamma, reader slots/norm/gate, pointer offsets.
    fp32 = (40 + 3*len(layers))*d + 36*w + 2*32*64 + 32*32 + 32
    # Count only the decoder, its input projection, logits and pointer projections
    # that recur on every emit. The full block preparation and clean writer vary.
    recurring = emissions*(body + 2*d*e + text*e + emission_head)
    return dict(
        prepared_bf16_values=bf16, retained_fp32_values=fp32, converted=converted,
        source_storage_bytes=4*(bf16+fp32), additional_storage_bytes=2*bf16+4*fp32,
        combined_storage_bytes=6*bf16+8*fp32, setup_cast_output_bytes=2*bf16,
        native_recurring_cast_output_bytes=2*recurring,
        native_text_slice_cast_output_bytes=2*emissions*text*e,
    )


def prepared(net):
    """Return a context manager for a frozen, single-thread CPU F2 pool."""
    from .pool import prepare
    return prepare(net)
