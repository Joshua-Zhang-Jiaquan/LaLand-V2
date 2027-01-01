"""Rebuild the paired schedule from the metadata join without the planner."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

DOMAINS = ("en", "zh", "math", "qa")
TILE = 4096
WIDTH = 128 * TILE
PRIOR = 64 * TILE + 1


def check(ok):
    if not ok:
        raise ValueError("invalid paired training schedule")


def recompute(records, hosts, baseline, expected):
    """Use raw record fields, integer tile coordinates and independently sorted hosts."""
    check(set(expected) == set(baseline) == set(DOMAINS))
    sources, slots, parents, occupied = {}, {}, set(), set()
    for t in records:
        d, _, tag = t.source.partition("_")
        key = (t.group, t.offset)
        check(d in DOMAINS and tag and key not in parents)
        check(all(type(n) is int and n >= 0 for n in (*key, t.take, t.length)))
        check(0 < t.take <= WIDTH and t.take + PRIOR < t.length <= 2 * WIDTH)
        parents.add(key)
        tiles = min(128, (t.length - t.take) // TILE)
        sources.setdefault(t.source, []).append((-tiles, key, t.length))
    for h in hosts:
        check(h.domain in DOMAINS and (h.step, h.row) not in occupied)
        check(
            type(h.step) is type(h.row) is int
            and 11651 <= h.step <= 11778
            and 0 <= h.row < 16
        )
        occupied.add((h.step, h.row))
        slots.setdefault((h.domain, h.step), []).append(h.row)

    rows, steps, distances = {}, set(), set()
    commitment = sha256()
    for d in DOMAINS:
        n = expected[d]
        native = baseline[d]
        eligible = sorted((s, g) for s, g in sources.items() if s.startswith(d + "_"))
        pairs, seats = [], []
        enough = 0
        for source, group in eligible:
            pool = sorted(x for x in group if x[0] <= -67)
            enough += len(pool)
            for i in range(1, len(pool), 2):
                pairs.append((pool[i][0], source, pool[i - 1][1:], pool[i][1:]))
        count = 0
        for (domain, step), indices in sorted(slots.items()):
            if d == domain:
                ordered = sorted(indices)
                count += len(ordered)
                seats.extend(
                    (step, ordered[j - 1], ordered[j])
                    for j in range(1, len(ordered), 2)
                )
        check(type(n) is type(native) is int and 0 <= count <= n)
        check(0 <= native <= (n - count) * (WIDTH - PRIOR))
        row = dict(
            ordinary_positions=n * WIDTH,
            native_strict=native,
            tails=sum(len(g) for _, g in eligible),
            long_enough=enough,
            with_partner=2 * len(pairs),
            host_pairs=len(seats),
            placed=0,
            replaced=0,
            crossed=0,
            measured=0,
            intact_strict=native,
            exchanged_strict=native,
        )
        for (neg, _, left, right), (step, a, b) in zip(sorted(pairs), seats):
            steps.add(step)
            size = -neg * TILE
            # The final measured tiles receive the odd tile, if any.
            measured = ((-neg - 64) // 2) * TILE
            split = WIDTH - measured - 65 * TILE
            start = WIDTH - size
            crossing = split - start
            check(0 < crossing < PRIOR and measured - crossing in (0, TILE))
            check(split + PRIOR <= WIDTH - measured)
            distances.add((WIDTH - measured) - (split - 1))
            for slot, (key, stop), (other, end) in ((a, left, right), (b, right, left)):
                first = [key, stop - size, stop - size + crossing]
                last = [key, first[2], stop]
                donor = [other, end - size, end - size + crossing]
                line = [d, step, slot, size, first, last, donor, last]
                commitment.update(
                    (json.dumps(line, separators=(",", ":")) + "\n").encode()
                )
                row["placed"] += 1
                row["replaced"] += size
                row["crossed"] += crossing
                row["measured"] += measured
                # First qualifying index in the intact crop or after the new join.
                row["intact_strict"] += WIDTH - (start + PRIOR)
                row["exchanged_strict"] += WIDTH - (split + PRIOR)
        check(row["placed"] == min(row["with_partner"], 2 * len(seats)))
        check(row["intact_strict"] - row["exchanged_strict"] == row["crossed"])
        rows[d] = row
    check(distances == ({266241} if steps else set()))
    total = {k: sum(r[k] for r in rows.values()) for k in rows["en"]}
    return dict(
        by_domain=rows,
        total=total,
        affected_updates=len(steps),
        min_target_distance=min(distances, default=None),
        schedule_sha256=commitment.hexdigest(),
    )


def run(pilot):
    from . import scan

    ref = scan.inputs()
    tails = scan.join(pilot, ref)
    hosts, native = scan.slots(pilot, tails, ref)
    result = recompute(tails.values(), hosts, native, ref["quotas"])
    return dict(protocol=scan.PINS, coverage="ordinary training metadata", **result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--pilot", type=Path, required=True)
    print(
        json.dumps(
            run(parser.parse_args().pilot), sort_keys=True, indent=2, allow_nan=False
        )
    )
