"""Exact array payload and dot-product work. Deliberately independent of any address fit."""

from . import ARMS, BASE, LOCAL, PRIOR, TARGETS, WIDTH


def count(name, positions=PRIOR, queries=TARGETS + 2):
    if name not in ARMS or any(type(n) is not int or n < 1 for n in (positions, queries)):
        raise ValueError("invalid archive geometry")
    bits = BASE[name]
    d = 320 // bits
    z = name == "Z"
    static = 4 * (WIDTH * (d + 1) + d * (2 * (1 << bits) - 1)) + 8
    size = positions * (1 + (4 * d if z else 40))
    other = LOCAL * WIDTH * 2 + (positions + LOCAL) * 4
    return dict(axes=d, archive=size, shared=static, other=other,
                total=static + size + other,
                write_mac=positions * WIDTH * d,
                query_mac=queries * WIDTH * (d + 1),
                read_mac=queries * d * (positions if z else 256),
                gather_add=0 if z else positions * queries * 40)


def render():
    lines = [
        "# Cost of one projected archive", "",
        "All rows use 12,288 earlier events, 4,096 recent states and 258 address queries "
        "at width 640. Sizes count array elements in bytes. The shared book includes one "
        "FP32 mean, the FP32 basis, FP32 cuts and reconstruction values plus one FP64 scale. "
        "Even Z is charged for the entire book used in this implementation.", "",
        "| Code | Axes | Earlier events | Shared book | Recent states and IDs | One request |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in ARMS:
        x = count(name)
        lines.append(f"| {name} | " + " | ".join(f"{x[k]:,}" for k in
                     ("axes", "archive", "shared", "other", "total")) + " |")
    lines += [
        "", "All packed codes use 40 bytes per position plus one byte of write surprise. "
        "Z stores 160 FP32 coordinates and one byte. Earlier BF16 keys alone cost 15,728,640 "
        "bytes. Cluster uses 506,880 bytes including its selectors and confidence. The "
        "per-request comparison includes all 16,384 IDs at four bytes each. Multiple requests "
        "can share a book. Each row stands alone.", "",
        "## Earlier address scores", "",
        "| Code | Encode MAC | Query MAC | Table or direct MAC | Gather and add |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in ARMS:
        x = count(name)
        lines.append(f"| {name} | " + " | ".join(f"{x[k]:,}" for k in
                     ("write_mac", "query_mac", "read_mac", "gather_add")) + " |")
    lines += [
        "", "A MAC is a multiply-accumulate. Encoding includes the projection of every earlier key. "
        "Query work includes the mean and all retained directions. For each packed address, "
        "the reader builds 40 tables of 256 entries using 320 / bits coordinates in total, "
        "then retrieves and adds one term per byte and event. Z multiplies by all retained "
        "coordinates directly. Exact BF16 keys with FP32 dots would use "
        f"{TARGETS + 2:,} × {PRIOR:,} × {WIDTH:,} = {(TARGETS + 2) * PRIOR * WIDTH:,} MACs "
        "for the earlier events alone.", "",
        "These counts leave out training, the neural pass, confidence computation, recent "
        "products, comparisons and packing, precision conversions, scale and offset "
        "operations, subsequent event scoring, scratch buffers and allocator overhead. "
        "The Python reader uses FP64 intermediates. It materializes the old score matrix "
        "in FP32. Neither peak memory nor elapsed time follows from stored bytes or MACs.", "",
    ]
    return "\n".join(lines)
