"""Transparent counters for one archive and the work of forming earlier scores."""

from . import ARMS, BASE, LOCAL, PRIOR, TARGETS, WIDTH


# Pairs give the block width and the bits per coordinate.
BLOCKS = {
    "M": ((160, 4), (320, 2)),
    "D4": ((320, 4),),
    "D2": ((640, 2),),
    "Raw": ((640, 2),),
    "H": ((80, 4), (160, 2)),
}


def count(name, positions=PRIOR, queries=TARGETS + 2):
    if type(name) is not str or name not in ARMS or any(
            type(n) is not int or n < 1 for n in (positions, queries)):
        raise ValueError("invalid archive geometry")
    blocks = BLOCKS[BASE[name]]
    d = sum(width for width, _ in blocks)
    exact = name == "Z"
    code = 4 * d if exact else sum(width * bits for width, bits in blocks) // 8
    shared = 4 * (WIDTH * (d + 1) + sum(w * (2 * (1 << b) - 1) for w, b in blocks))
    archive = positions * (code + 1)
    other = LOCAL * WIDTH * 2 + (positions + LOCAL) * 4
    return dict(axes=d, key=code, archive=archive, shared=shared, other=other,
                total=shared + archive + other,
                write_mac=0 if name == "Raw" else positions * WIDTH * d,
                query_mac=queries * WIDTH * (1 if name == "Raw" else d + 1),
                read_mac=queries * d * (positions if exact else 256),
                gather_add=0 if exact else positions * queries * code)


def render():
    lines = [
        "# Storage and earlier score work per request", "",
        "Count array payloads at width 640 over 12,288 earlier events and 4,096 recent "
        "states. A key excludes its one-byte write surprise. Earlier events include both. "
        "The shared book contains the FP32 mean, directions, cuts and reconstruction values. "
        "Recent storage includes the BF16 crop and four bytes per ID for the whole history. "
        "Each row pays for one full book. Multiple requests could share it.", "",
        "| Arm | Axes | Key bytes | Earlier events | Shared book | Recent and IDs | Total bytes |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ARMS:
        x = count(name)
        lines.append(f"| {name} | " + " | ".join(f"{x[k]:,}" for k in
                     ("axes", "key", "archive", "shared", "other", "total")) + " |")
    lines += [
        "", "For reference, 12,288 BF16 keys alone take 15,728,640 bytes. "
        "M divides those key bytes by eight. Its complete earlier payload including surprise "
        "is 1,978,368 bytes. This ratio applies only to earlier key storage. Z includes "
        "even the unused cuts and reconstruction values of the book it holds.", "",
        "## Forming earlier dot products", "",
        "| Arm | Write projection MAC | Query projection MAC | Table or direct MAC | Gather and add |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in ARMS:
        x = count(name)
        lines.append(f"| {name} | " + " | ".join(f"{x[k]:,}" for k in
                     ("write_mac", "query_mac", "read_mac", "gather_add")) + " |")
    lines += [
        "", "One MAC counts one multiply and accumulate. Charge one write per earlier "
        "event and 258 queries including projection of the mean. Raw skips both "
        "identity products. Each packed byte indexes a table of 256 values. Z reads "
        "every projected coordinate directly. A dense reference would use "
        f"{(TARGETS + 2) * PRIOR * WIDTH:,} MACs for the earlier dot products.", "",
        "The codes still require a scan of every earlier event. The reference uses FP64 "
        "intermediates and materializes the earlier matrix of FP32 scores. Counts exclude "
        "training, the neural pass, surprise and recent products, comparisons and packing, "
        "conversions, offsets, later scoring, scratch space and allocator overhead. They "
        "cannot establish end-to-end speed, peak memory or a bounded total history.", "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    print(render(), end="")
