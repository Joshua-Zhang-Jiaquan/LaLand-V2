"""Generated development-only layouts. Only the generator knows the value slots."""

from hashlib import sha256
from random import Random

from equality_probe.binding import ADDRESSES, LAYOUTS, Question
from equality_probe.design import LABELS, Quartet
from pair_access import need

VARIANTS = ("fresh", "common", "split", "unseen", "distractors")


def variants(index):
    """Four queries on four counterfactual archives for each of five matched views."""
    need(type(index) is int and index in range(LAYOUTS), "layout")
    seed = f"pair-probability-v1/42/{index}".encode()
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
                 and max(ids) < min(LABELS), "invalid archive")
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
