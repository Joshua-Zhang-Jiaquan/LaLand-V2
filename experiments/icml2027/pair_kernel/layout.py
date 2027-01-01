"""Mirror pair_probability.layout with an independent seed. Check every historical layout."""

from hashlib import sha256
from random import Random

from equality_probe.binding import ADDRESSES, LAYOUTS, Question
from equality_probe import binding, design
from equality_probe.design import Quartet
from pair_access import need
from pair_probability.layout import VARIANTS, variants as previous


def generate(index, namespace):
    """Four queries on four counterfactual archives for each of five matched views."""
    need(type(index) is int and index in range(LAYOUTS), "layout")
    seed = f"{namespace}/42/{index}".encode()
    rng = Random(int.from_bytes(sha256(seed).digest(), "big"))
    shift = rng.randrange(1, 16)
    pages = [x + ((shift >> i) & 1) for i, x in enumerate(ADDRESSES)]
    rng.shuffle(pages)
    symbols = bytes(rng.sample(range(48, 80), 32))
    keys = [symbols[j:j+8] for j in range(0, 32, 8)]
    base = bytearray(rng.randrange(48) for _ in range(1264))
    for p, key in zip(pages, keys, strict=True):
        base[16*p:16*p+8] = key
    order = tuple(rng.sample(range(4), 4))
    noise = rng.getrandbits(32)
    slots = dict(common=[rng.randrange(8, 15)] * 4, split=rng.sample((8, 10, 12, 14), 4))
    clutter = [rng.sample(range(8, 15), 2) for _ in pages]

    result = {}
    for mode in VARIANTS:
        value = 82 if mode == "unseen" else 80
        origins = [16*p for p in pages]
        positions = [start + j for start, j in zip(origins, slots.get(mode, [15]*4), strict=True)]
        ordered = sorted(positions) + [1280]
        need(all(b-a-1 > 255 for a, b in zip(ordered, ordered[1:])), "local shortcut")
        archives = []
        for assignment in range(4):
            ids = base.copy()
            for j, start in enumerate(origins):
                bit = assignment // 2 if j < 2 else assignment % 2
                ids[start+15] = value + (bit ^ (j % 2))
                v = positions[j]
                ids[start+15], ids[v] = ids[v], ids[start+15]
                if mode == "distractors":
                    a, b = clutter[j]
                    ids[start+a], ids[start+b] = 80, 81
            need(sorted(ids[p] for p in positions) == [value, value, value+1, value+1]
                 and max(ids) <= 83, "invalid archive")
            archives.append(bytes(ids))
        questions = []
        for k in range(4):
            a, b = k // 2, 2 + k % 2
            query = keys[a] + keys[b]
            indices = tuple(ab ^ k for ab in range(4))
            rows = tuple(archives[idx] + query + bytes(32) for idx in indices)
            for row, (x, y) in zip(rows, ((0, 0), (0, 1), (1, 0), (1, 1)), strict=True):
                need(len(row) == 1312 and row[1264:1280] == row[origins[a]:origins[a]+8]
                     + row[origins[b]:origins[b]+8]
                     and (row[positions[a]], row[positions[b]]) == (value+x, value+y),
                     "wrong generated question")
            questions.append(Question(Quartet(rows, order, noise),
                                      tuple(sorted((pages[a], pages[b]))), indices))
        result[mode] = tuple(questions)
    return result


def transfer():
    reused = [previous(i) for i in range(LAYOUTS)]
    replica = [generate(i, "pair-kernel-v1") for i in range(LAYOUTS)]
    archives, queries = set(), set()
    for i, old in enumerate(reused):
        need(generate(i, "pair-probability-v1") == old, "generator diverged")
        for layout in (old, replica[i]):
            archives.update(r[:-48] for r in layout["fresh"][0].q.rows)
            queries.update(x.q.rows[0][-48:-32] for x in layout["fresh"])
    need(len(archives) == len(queries) == 8*LAYOUTS, "repeated archive or query")
    # Check both namespaces against the earlier two-record and binding sources.
    def disjoint(q):
        need(q.rows[0][-48:-32] not in queries and all(x[:-48] not in archives for x in q.rows),
             "new panel reused earlier query or archive")

    for i in range(design.UPDATES):
        disjoint(design.quartet(True, i, 640))
    for length in design.LENGTHS:
        for i in range(design.FAMILIES):
            disjoint(design.quartet(False, i, length))
    for i in range(LAYOUTS):
        for question in binding.panel(i):
            disjoint(question.q)
    return reused, replica
