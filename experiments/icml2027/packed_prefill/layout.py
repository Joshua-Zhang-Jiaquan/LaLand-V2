"""Integer page grouping and logical destination sizes. No tensor imports."""

CHUNK, PAGE, BLOCK = 4096, 16, 32


def layout(tokens):
    """Simulate archive.Pages.append using page counts only."""
    if type(tokens) is not int or not 0 < tokens <= 524288 or tokens % BLOCK:
        raise ValueError("expected a positive block-aligned length up to 524288")
    pieces = tuple(min(CHUNK, tokens - start) // PAGE for start in range(0, tokens, CHUNK))
    groups, merged = [], 0
    for pages in pieces:
        while groups and groups[-1].bit_length() <= pages.bit_length():
            pages += groups.pop()
            merged += pages
        groups.append(pages)
    return pieces, tuple(groups), merged


def estimate(tokens, batch, kv_heads, dh, element_bytes, *, single="copy"):
    """Compare four destination operations with unchanged segmentation."""
    if type(single) is not str or single not in ("copy", "compact", "native"):
        raise ValueError("unknown final single-piece policy")
    if any(
        type(v) is not int or v <= 0 for v in (batch, kv_heads, dh, element_bytes)
    ) or element_bytes not in (2, 4):
        raise ValueError("expected positive dimensions and BF16 or FP32 storage")
    pieces, groups, merged = layout(tokens)
    page_bytes = batch * PAGE * (2 * kv_heads * dh * element_bytes + 4)
    index_bytes = batch * (1 << 19) * 3 * 4
    archive = (tokens // PAGE) * page_bytes
    # All pieces except possibly the final one are CHUNK. A merge therefore
    # exceeds CHUNK, and each final group no larger than CHUNK is a single piece.
    alone = sum(g for g in groups if g <= CHUNK // PAGE)
    direct = 0
    if single == "native":
        direct = alone * page_bytes
    elif single == "compact":
        direct = alone * batch * PAGE * (kv_heads * dh * element_bytes + 4)
    cat = merged * page_bytes
    clones = (len(pieces) - 1) * index_bytes
    old = batch * (tokens // BLOCK) * kv_heads * (2 * dh) * (dh + 1) * 4
    return dict(
        segments=len(pieces),
        pages=tokens // PAGE,
        chunks=len(groups),
        archive_bytes=archive,
        native_archive_cat_bytes=cat,
        packed_archive_copy_bytes=archive - direct,
        index_bytes=index_bytes,
        index_reuses=len(pieces) - 1,
        native_index_clone_bytes=clones,
        packed_index_clone_bytes=0,
        omitted_old_cat_bytes=old,
        net_copy_bytes_saved=cat + clones + old - archive + direct,
    )
