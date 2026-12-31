"""Regenerate the benchmark streams and verify C++ output digests with the Python reference."""

import json
from pathlib import Path

from suffix_cache.index import Index as Reference

from .bench import verify

MASK = (1 << 64) - 1


def generated(pattern, count):
    seed = 20261231
    first = []
    for position in range(count):
        if pattern == "cyclic":
            yield position % 257
            continue
        seed = (seed + 0x9E3779B97F4A7C15) & MASK
        x = (seed ^ (seed >> 30)) * 0xBF58476D1CE4E5B9 & MASK
        x = (x ^ (x >> 27)) * 0x94D049BB133111EB & MASK
        token = (x ^ (x >> 31)) % 248070
        if pattern == "doubled":
            slot = position % 64
            if slot == 0:
                first = []
            if slot < 32:
                first.append(token)
            else:
                token = first[slot - 32]
        yield token


def check(row):
    h = row["horizon"]
    stream = generated(row["pattern"], h + row["steps"])
    reference = Reference(h)
    for _ in range(h):
        reference.append(next(stream))
    digest = 14695981039346656037
    candidates = active = 0
    for x in stream:
        matches = reference.lookup()
        active += bool(matches)
        candidates += len(matches)
        digest = (digest ^ len(matches)) * 1099511628211 & MASK
        for candidate in matches:
            for word in candidate:
                digest = (digest ^ word) * 1099511628211 & MASK
        reference.append(x)
    if (active, candidates, str(digest)) != (row["active"], row["candidates"], row["checksum"]):
        raise ValueError(f"trace mismatch for {h}, {row['pattern']}")


if __name__ == "__main__":
    data = json.loads(Path(__file__).with_name("result.json").read_text())
    verify(data)
    for item in data["rows"]:
        check(item)
        print("Matched", item["horizon"], item["pattern"], flush=True)
