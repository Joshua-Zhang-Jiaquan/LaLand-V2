"""Logical counts for a single row with 4,096-position cuts and groups of 16."""

from __future__ import annotations

import json
from math import ceil

WIDTHS = (16_384, 15_936, 65_536, 131_072, 262_144, 524_288)


def audit(width, size="200m"):
    segment, group = 4096, 16
    if size not in ("200m", "1b") or width not in WIDTHS:
        raise ValueError("unexpected model or context")
    if width == 16_384:
        segment = width
    d, h, layers = (640, 128, 28) if size == "200m" else (1536, 256, 36)
    prefixes = list(range(segment, width, segment)) + [width]
    chunks = []
    events = prefix_work = coarse = gather_slots = merge_positions = 0
    saved = set()
    offset = 0
    grouped = len(prefixes) > group
    for i, end in enumerate(prefixes, 1):
        length = end - offset
        prefix_work += end
        coarse += length // 32 * (end // 128)
        events += length // 16 * 31
        start = offset
        while (
            chunks and (chunks[-1][1] - chunks[-1][0]).bit_length() <= (end - start).bit_length()
        ):
            start = chunks.pop()[0]
            merge_positions += end - start
        chunks.append((start, end))
        gather_slots += length // 32 * 3 * len(chunks)
        if end < width and (not grouped or i % group == 0):
            saved.update(chunks)
        offset = end
    kept = sum(b - a for a, b in saved)
    # K and V, BF16, per-layer KV width h. The research model shares one bank.
    kv = 2 * 2 * h
    return dict(
        model=size,
        width=width,
        cuts=len(prefixes),
        group_replay=grouped,
        prefix_positions=prefix_work,
        merge_positions=merge_positions,
        exhaustive_region_scores=coarse,
        lexical_sort_events=events,
        lexical_posting_probes=62 * (width // 32),
        lexical_token_comparisons=62 * 16 * 16 * (width // 32),
        lexical_index_snapshot_bytes=len(prefixes) * 6 * 2**20,
        kv_forward_physical_page_reads=gather_slots,
        shared_kv_cache_bytes=kv * width,
        shared_boundary_kv_bytes=kv * kept,
        shared_kv_dense_zero_bytes=kv * prefix_work,
        sparse_control_kv_cache_bytes=kv * width * layers,
        sparse_control_boundary_kv_bytes=kv * kept * layers,
        sparse_control_kv_dense_zero_bytes=kv * prefix_work * layers,
        dense_control_boundary_kv_bytes=kv
        * layers
        * (
            max(e for e in prefixes if e < width and (not grouped or (e // segment) % group == 0))
            if saved
            else 0
        ),
        dense_causal_forward_attention_flops=2 * layers * d * width * (width + 1),
        window_padded_forward_attention_flops=4
        * layers
        * d
        * sum(
            ceil((end - beg) / 128) * 128 * 1151
            for beg, end in zip([0] + prefixes[:-1], prefixes, strict=True)
        ),
    )


if __name__ == "__main__":
    print(json.dumps([audit(w, size) for size in ("200m", "1b") for w in WIDTHS], indent=2))
