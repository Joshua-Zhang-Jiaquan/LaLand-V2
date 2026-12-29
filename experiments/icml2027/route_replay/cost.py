"""Account for lexical operator work. Independent of autograd, allocator or accelerator timing."""

WIDTHS = (16384, 65536, 131072, 262144, 524288)
SHAPES = ("mixed", "repeated")
SEGMENTS = (2048, 4096)
TILE = 4096
INDEX = 2 * 262144 * 3 * 4
ORDERS = (("native", "saved"), ("saved", "native")) * 2


def sweep_grid():
    for n in WIDTHS:
        for shape in SHAPES:
            for segment in SEGMENTS:
                yield n, shape, segment, 2
                if segment == 4096 and n > 65536:
                    yield n, shape, segment, 3


def budget(n, segment, sweeps):
    """The two methods share the original stream's placement, raw archive and K/V.

    count_bytes includes only known explicit tensor payloads. For fixed sizes
    the original archive's chunk count is popcount(cuts_so_far). Each query
    gathers its previous raw page and 62 candidate slots from every chunk.
    """
    if not all(type(t) is int for t in (n, segment, sweeps)) or (
        n not in WIDTHS or segment not in SEGMENTS or sweeps not in (2, 3)
    ):
        raise ValueError("unsupported analysis grid")
    cuts, tiles = n // segment, n // TILE
    per_block = 63 * 16 * 4
    native_blocks = sum(i.bit_count() for i in range(1, cuts + 1)) * (segment // 32)
    # The flat replay isolates the cost of holding each input posting snapshot
    # alive until that cut is revisited. An actual nested group need not retain
    # them simultaneously. This does not count transient outputs during replay.
    return dict(
        native=dict(
            lookups=cuts * sweeps,
            sorted_events=sweeps * (n // 16) * 31,
            posting_writes=cuts * sweeps * INDEX,
            retained_postings=(cuts - 1) * INDEX,
            raw_gather_bytes=sweeps * native_blocks * per_block,
        ),
        saved=dict(
            lookups=tiles,
            sorted_events=(n // 16) * 31,
            posting_writes=tiles * INDEX,
            retained_plan=n,
            scratch_raw_bytes=4 * n,
            raw_gather_bytes=(n // 32) * per_block,
            read_decoded_bytes=sweeps * n * 4,
        ),
    )


def nested_retention(n, segment, group=16):
    """A structural upper count of the row's live native input posting snapshots.

    At group boundaries the outer checkpoint holds the start of each group
    after the first. Rebuilding one group needs at most group minus one new
    internal starts. Excludes current output and temporary posting allocations.
    """
    if any(type(v) is not int or v < 1 for v in (n, segment, group)) or n % segment:
        raise ValueError("unaligned structural example")
    cuts = n // segment
    groups = (cuts + group - 1) // group
    return (groups - 1 + min(group, cuts) - 1) * INDEX
