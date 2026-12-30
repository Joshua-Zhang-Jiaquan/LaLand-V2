"""Fixed replica assignment, ID reassembly and logical K/V capacity."""

from typing import NamedTuple

from resident_cache.storage import require

SPANS = (16384, 65536, 131072, 262144, 524288)
FAMILIES = ("dense", "sparse", "hybrid")
NEW_IDS = 256


class Partition(NamedTuple):
    rank: int
    rows: tuple[int, ...]
    seeds: tuple[int, ...]


def order(batch, seed=42):
    require(type(batch) is int and batch in (1, 8), "unsupported batch")
    require(type(seed) is int and seed >= 0, "invalid global seed")
    width = 1 if batch == 1 else 2
    result = []
    for start in range(0, batch, width):
        rows = tuple(range(start, start + width))
        seeds = tuple((seed + 1000003 * row) % 2**32 for row in rows)
        result.append(Partition(start // width, rows, seeds))
    return tuple(result)


def collect(outputs, *, batch, seed, vocab):
    """Reject missing, duplicate or mislabeled shards. Allow out-of-order arrival."""
    target = order(batch, seed)
    require(type(vocab) is int and vocab > 0, "invalid vocabulary")
    seen = set()
    rows = [None] * batch
    for part, answers in outputs:
        require(
            type(part) is Partition
            and type(part.rank) is int
            and 0 <= part.rank < len(target)
            and part.rank not in seen
            and part == target[part.rank]
            and all(type(i) is int for i in (*part.rows, *part.seeds))
            and type(answers) is list
            and len(answers) == len(part.rows),
            "unmatched replica",
        )
        seen.add(part.rank)
        for i, answer in zip(part.rows, answers, strict=True):
            require(
                type(answer) is list
                and len(answer) == NEW_IDS
                and all(type(x) is int and 0 <= x < vocab for x in answer),
                "incomplete or invalid response",
            )
            rows[i] = answer
    require(len(seen) == len(target), "missing replica")
    return rows


def payload(cfg, *, local_batch, span, bytes_per_element=2):
    """Capacity on one rank. Exclude partial blocks, weights, index and workspace."""
    require(
        cfg.family in FAMILIES
        and type(local_batch) is int
        and local_batch in (1, 2, 4, 8)
        and type(span) is int
        and 0 < span <= cfg.max_seq
        and span % 32 == 0
        and type(bytes_per_element) is int
        and bytes_per_element in (2, 4),
        "unexpected full-cache geometry",
    )
    return local_batch * span * cfg.layers * cfg.kv_heads * cfg.dh * 2 * bytes_per_element
