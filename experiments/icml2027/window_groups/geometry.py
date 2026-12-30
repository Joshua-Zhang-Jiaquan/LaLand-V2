"""Logical shape and byte counts for one synthetic replica of the S35 training stack."""

from dataclasses import dataclass
import json

GROUPS = (2, 4, 8, 16)
MAX_CALL_PAIRS = 1 << 27
MAX_PACKED_BYTES = 512 << 20


@dataclass(frozen=True)
class Layout:
    pad: int
    tail: int
    width: int
    tiles: int
    calls: int


def layout(b, h, kv, n, d, length, window, tile, group, *, itemsize, cpu):
    """Validate the complete shape before allocating padding, masks or packed tensors."""
    if not all(
        type(x) is int and x > 0 for x in (b, h, kv, n, d, length, window, tile, group, itemsize)
    ):
        raise ValueError("positive integer dimensions required")
    if group not in GROUPS or not 2 <= window <= 1024 or tile > 128 or n > 16384:
        raise ValueError("outside the grouped window experiment")
    past = length - n
    if h % kv or not 0 <= past < window:
        raise ValueError("invalid grouped heads or cache length")
    if (
        b > 4
        or h > 10
        or d > 64
        or b * kv * d > 512
        or itemsize not in (2, 4, 8)
        or (not cpu and itemsize != 2)
    ):
        raise ValueError("outside the storage envelope")
    if length <= window:
        if cpu and b * h * n * length > 1 << 22:
            raise ValueError("CPU reference size exceeded")
        return None
    tail = (-n) % tile
    width = window + tile - 1
    tiles = (n + tail) // tile
    pairs = b * h * tile * width
    packed = b * tiles * d * (h * tile + 2 * kv * width) * itemsize
    if (
        pairs * min(tiles, group) > MAX_CALL_PAIRS
        or pairs * tiles > 1 << 30
        or packed > MAX_PACKED_BYTES
        or (cpu and (pairs * tiles > 1 << 22 or packed > 16 << 20))
    ):
        raise ValueError("tile storage envelope exceeded")
    return Layout(window - 1 - past, tail, width, tiles, (tiles + group - 1) // group)


def estimate(group):
    """Exact logical counts under the documented compact BF16 storage assumptions."""
    b, h, kv, n, d, w, t = 4, 10, 2, 16384, 64, 1024, 128
    layers, keep, ranks = 28, 6, 8
    plan = layout(b, h, kv, n, d, n, w, t, group, itemsize=2, cpu=False)
    active = min(group, plan.tiles)
    # One rank, one active group and one layer. Logical payloads can alias.
    q = b * h * t * d * 2
    key = b * kv * plan.width * d * 2
    mask = b * t * plan.width
    lse = b * h * t * 4
    packed = q + 2 * key
    retained = packed + q + 2 * mask + lse
    calls = plan.calls * ranks
    pairs = b * h * plan.tiles * t * plan.width * ranks
    return dict(
        group=group,
        tiles_per_rank=plan.tiles,
        keys_per_tile=plan.width,
        calls_per_rank_per_layer=plan.calls,
        calls_per_update=dict(
            forward=layers * calls,
            recompute=(layers - keep) * calls,
            backward=layers * calls,
            total=(3 * layers - keep) * calls,
        ),
        visible_pairs_per_sequence_head=n * w - w * (w - 1) // 2,
        rectangle_pairs_per_sequence_head=plan.tiles * t * plan.width,
        attention_matrix_flops_per_update=pairs * d * (4 * (2 * layers - keep) + 10 * layers),
        rank_group_bytes=dict(
            packed_qkv=active * packed,
            output=active * q,
            boolean_mask=active * mask,
            bf16_bias=active * 2 * mask,
            one_hypothetical_fp32_rectangle=active * 4 * h * mask,
            backward_dq_dk_dv=active * packed,
        ),
        rank_layer_bytes=dict(
            padded_qkv=b * d * 2 * (h * n + 2 * kv * (n + w - 1)),
            packed_q=plan.tiles * q,
            packed_key_or_value=plan.tiles * key,
            saved_qkv_output_bias_lse=plan.tiles * retained,
            output_chunk_copies=plan.tiles * q,
            concatenated_output=plan.tiles * q,
            backward_split_inputs=plan.tiles * packed,
            largest_split_concatenation=plan.tiles * max(q, key),
            bf16_bias_if_head_expanded=plan.tiles * 2 * mask * h,
            bf16_kv_if_head_expanded=plan.tiles * 2 * key * (h // kv),
        ),
        rank_six_kept_layers_saved_qkv_output_bias_lse_bytes=keep * plan.tiles * retained,
    )


if __name__ == "__main__":
    print(json.dumps({g: estimate(g) for g in GROUPS}, sort_keys=True, indent=2))
