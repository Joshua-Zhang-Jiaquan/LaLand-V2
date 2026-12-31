"""Count logical work for one streamed, autoregressive lexical research row.

This pure arithmetic model never loads a training release or starts a model.
Replay counts are named scenarios, not observations of checkpoint early stop.
"""

import argparse
import json


WIDTHS = (65536, 131072, 262144, 524288)
SEGMENTS = (2048, 4096, 8192, 16384)
TILES = (256, 512, 1024)
SHAPES = {"200m": (256, 128), "1b": (512, 256)}  # embedding width, total KV width
INDEX = 2 * (1 << 18) * 3 * 4
VOCAB = 248070


def _archives(cuts):
    """Unique intervals are expressed in segments. Each merge materializes its union."""
    chunks, archives, copied = [], [], 0
    for stop in range(1, cuts + 1):
        start = stop - 1
        while chunks and chunks[-1][1] - chunks[-1][0] <= stop - start:
            start = chunks.pop()[0]
            copied += stop - start
        chunks.append((start, stop))
        archives.append(tuple(chunks))
    return archives, copied


def _boundaries(archives, starts, segment, kv):
    """Logical input snapshots, deduplicating shared chunk intervals."""
    intervals = {item for cut in starts for item in archives[cut - 1]}
    tokens = segment * sum(b - a for a, b in intervals)
    return dict(
        input_indices=len(starts),
        posting_bytes=INDEX * len(starts),
        distinct_chunk_positions=tokens,
        kv_bytes=tokens * 4 * kv,
        raw_id_bytes=tokens * 4,
    )


def _retained(archives, segment, group, kv):
    cuts = len(archives)
    direct = _boundaries(archives, range(1, cuts), segment, kv)
    if cuts <= group:
        return dict(forward=direct, with_group_rebuild=direct, bypass_outer=direct)
    starts = set(range(group, cuts, group))
    inside = [
        _boundaries(archives, starts | set(range(i + 1, min(i + group, cuts))), segment, kv)
        for i in range(0, cuts, group)
    ]
    # Component maxima need not occur in the same group. No peak-memory claim.
    return dict(
        forward=_boundaries(archives, starts, segment, kv),
        with_group_rebuild={k: max(item[k] for item in inside) for k in direct},
        bypass_outer=direct,
    )


def _visits(archives, segment, visits):
    """Work if every listed visit reaches lexical lookup, including padded probes."""
    q = segment // 32
    calls = len(visits)
    chunk_queries = q * sum(len(archives[i]) for i in visits)
    active = sum(max(0, min(segment, (i + 1) * segment - 4096)) // 32 for i in visits)
    return dict(
        segment_visits=calls,
        sorted_events=calls * (segment // 16) * 31,
        posting_snapshot_bytes=calls * INDEX,
        posting_probes=calls * q * 62,
        raw_gather_bytes=chunk_queries * 63 * 16 * 4,
        native_token_comparisons=calls * q * 62 * 16**2,
        optional_gate_eligible_blocks=active,
        optional_suffix_token_comparisons=active * 96,
        optional_cued_token_comparisons=active * 480,
    )


def _projections(active, tile, embed, extra):
    """Count nonempty target projections separately from calls on empty tensors."""
    nonempty = [(a + tile - 1) // tile for a in active]
    tiles = sum(nonempty)
    table = VOCAB * embed
    return dict(
        targets=sum(active),
        nonempty_forward_tiles=tiles,
        forward_calls_including_empty=sum(max(1, x) for x in nonempty),
        projection_forward_flops=2 * sum(active) * table,
        nonempty_forward_conversion_bytes=tiles * 6 * table,
        row_cache_bf16_bytes=2 * table,
        row_cache_forward_conversion_bytes_avoided=(tiles - 1) * 6 * table,
        # Direct forward + one inner segment replay + one inner CE replay.
        nonempty_tile_visit_scenarios={
            name: 3 * tiles + sum(nonempty[i] for i in outer)
            for name, outer in extra.items()
        },
    )


def audit(width=65536, segment=4096, group=16, tile=256, size="200m"):
    if (
        any(type(v) is not int for v in (width, segment, group, tile))
        or width not in WIDTHS or segment not in SEGMENTS or group < 1
        or tile not in TILES or size not in SHAPES
    ):
        raise ValueError("unsupported stream geometry")
    embed, kv = SHAPES[size]
    cuts = width // segment
    groups = (cuts + group - 1) // group
    archives, copied = _archives(cuts)
    all_cuts = list(range(cuts))
    # The outer checkpoint is enabled only when a row exceeds one group.
    # Compare explicit bypass, replay stopping before the last segment per
    # group, and complete outer visits. Keep the original grouping for bypass.
    outer = dict(
        bypass_outer=[],
        omit_last_per_group=(
            [i for i in all_cuts if (i+1) % group and i < cuts - 1] if groups > 1 else []
        ),
        full_outer=all_cuts if groups > 1 else [],
    )
    # The final 2,048 positions contain sixteen four-target answers in this
    # illustrative sparse pattern. Actual target counts vary by example.
    profiles = dict(ordinary=[segment] * cuts, sparse_example=[0] * (cuts - 1) + [64])
    return dict(
        width=width, segment=segment, group=group, tile=tile, size=size,
        cuts=cuts, groups=groups, outer_checkpoint=groups > 1,
        cycle_four_default_shape=(size == "200m" and (segment, group, tile) == (4096,16,256)),
        generic_stream_envelope=(segment in (2048,4096) and group <= 16 and tile == 256),
        forward=_visits(archives, segment, all_cuts),
        segment_visit_scenarios={
            name: _visits(archives, segment, all_cuts * 2 + again)
            for name, again in outer.items()
        },
        shared_archive=dict(
            terminal_kv_bytes=width * kv * 4,
            terminal_raw_id_bytes=width * 4,
            current_index_bytes=INDEX,
            merged_positions=copied * segment,
            merge_kv_and_raw_bytes=copied * segment * (4 * kv + 4),
            dense_kv_backward_zero_proxy_bytes=segment * cuts * (cuts + 1) // 2 * 4 * kv,
            boundaries=_retained(archives, segment, group, kv),
        ),
        tensors_per_cut_bytes=dict(
            one_bf16_kv_write=segment * 4 * kv,
            one_fp32_additive_scan=(segment // 16 + 1) * 2 * kv * 65 * 4,
            native_lexical_equality=(segment // 32) * 62 * 16**2,
            local_mixer_tail_bf16=255 * kv * 4,
            ordinary_bf16_logits_tile=tile * VOCAB * 2,
            ordinary_fp32_logits_tile=tile * VOCAB * 4,
            ordinary_one_fp32_logits_copy_if_all_tiles_retained=segment * VOCAB * 4,
        ),
        projections={k: _projections(v, tile, embed, outer) for k, v in profiles.items()},
    )


def comparison(size="200m"):
    """Compact sensitivity grid. Alternatives are arithmetic cases only."""
    output = []
    for width in WIDTHS:
        shapes = [(4096,16,256), (4096,8,256), (2048,16,256),
                  (8192,16,256), (16384,16,256), (4096,16,512)]
        if width > 65536:
            shapes.append((4096, width//4096, 256))
        for s, g, tile in shapes:
            r = audit(width, s, g, tile, size)
            archive = r["shared_archive"]
            output.append(dict(
                width=width, segment=s, group=g, tile=tile, size=size,
                generic_stream_envelope=r["generic_stream_envelope"],
                forward_cuts=r["cuts"], outer_checkpoint=r["outer_checkpoint"],
                omit_last_segment_visits=r["segment_visit_scenarios"]["omit_last_per_group"]["segment_visits"],
                full_outer_segment_visits=r["segment_visit_scenarios"]["full_outer"]["segment_visits"],
                forward_raw_gather_bytes=r["forward"]["raw_gather_bytes"],
                forward_snapshot_bytes=r["forward"]["posting_snapshot_bytes"],
                forward_boundary_index_bytes=archive["boundaries"]["forward"]["posting_bytes"],
                bypass_boundary_index_bytes=archive["boundaries"]["bypass_outer"]["posting_bytes"],
                forward_merge_positions=archive["merged_positions"],
                dense_kv_backward_zero_proxy_bytes=archive["dense_kv_backward_zero_proxy_bytes"],
                ordinary_nonempty_ce_tiles=r["projections"]["ordinary"]["nonempty_forward_tiles"],
                fp32_logits_tile_bytes=r["tensors_per_cut_bytes"]["ordinary_fp32_logits_tile"],
            ))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--width", type=int, choices=WIDTHS)
    parser.add_argument("--segment", type=int, choices=SEGMENTS)
    parser.add_argument("--group", type=int)
    parser.add_argument("--tile", type=int, choices=TILES)
    parser.add_argument("--size", choices=tuple(SHAPES), default="200m")
    parser.add_argument("--compare", action="store_true")
    a = parser.parse_args()
    options = {k:v for k,v in vars(a).items() if k != "compare" and v is not None}
    if a.compare and set(options) != {"size"}:
        parser.error("--compare accepts only --size")
    result = comparison(a.size) if a.compare else audit(**options)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
