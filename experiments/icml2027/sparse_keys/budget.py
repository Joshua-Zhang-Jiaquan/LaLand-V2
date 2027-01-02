"""Logical work of reading the earlier keys. Does not model memory traffic or latency."""

from archive_read import PRIOR, TARGETS
from rate_archive import budget

from . import ARMS


def count(name, positions=PRIOR, queries=TARGETS + 2):
    if (type(name) is not str or name not in (*ARMS, "M", "H")
            or any(type(x) is not int or x < 1 for x in (positions, queries))
            or positions % 24):
        raise ValueError("invalid policy or shape")
    b = budget.count("H" if name == "H" else "M", positions, queries)
    b["first"] = positions
    b["middle"] = b["last"] = 0
    b["ranked"] = 0
    if name in ("H", "M"):
        return b
    # In C/P the implementation skips unused byte tables, retaining the
    # projection onto the same M basis. A dedicated implementation could
    # also keep a shorter prefix of the key in these two controls.
    if name in ("C", "P"):
        b["read_mac"] = queries * 256 * (128 if name == "C" else 160)
        b["gather_add"] = queries * positions * (64 if name == "C" else 80)
        return b
    if name == "Cascade":
        b["middle"], b["last"] = 3 * positions // 8, positions // 8
        b["ranked"] = positions + b["middle"]
    else:
        b["middle"] = b["last"] = positions // 6
        if name in ("S", "Rotate"):
            b["ranked"] = positions
    b["gather_add"] = queries * (64 * b["first"] + 16 * b["middle"] + 80 * b["last"])
    return b


def render():
    out = [
        "# Work per query and retained event storage", "",
        "One query scores 12,288 earlier keys. All paths other than H use the same "
        "160-byte M codes in this comparison. Each event also holds one byte of write "
        "surprise. The last column charges the codebook, entire earlier archive, "
        "4,096 recent BF16 states and all 16,384 token IDs.", "",
        "| Path | Byte reads | Query projection MACs | Table MACs | Items ranked | Retained bytes |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in ("M", "H", *ARMS):
        b = count(name, queries=1)
        out.append(f"| {name} | " + " | ".join(f"{b[k]:,}" for k in
                   ("gather_add", "query_mac", "read_mac", "ranked", "total")) + " |")
    out.extend([
        "", "One byte read means using a stored code byte to look up one term "
        "and add it. A MAC is one multiply and accumulate. Table work charges "
        "all 256 entries per byte. Items ranked counts inputs to score-dependent "
        "selection, including both rounds for Cascade. It omits sorting comparisons, "
        "index writes and data movement. Stride and Recent use fixed positions.", "",
        "C and P could omit unused code bytes and directions in a dedicated store. "
        "They retain the full M archive here. H uses a separate shorter book. "
        "All methods still scan the full earlier history. The paired study "
        "forms 258 queries per history, with 256 scored targets.", "",
        "These counts exclude training, key construction, neural inference, the "
        "lexical index, surprise calculation, local scores, subsequent ranking, "
        "scratch arrays, allocator overhead and hardware effects such as cache-line "
        "fetches. Selection can outweigh the saved lookups. No speed or peak "
        "memory conclusion follows from this table.", "",
    ])
    return "\n".join(out)


if __name__ == "__main__":
    print(render(), end="")
