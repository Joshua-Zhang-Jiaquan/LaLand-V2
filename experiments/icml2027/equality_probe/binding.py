"""Matched record sets. Each archive is queried four ways without changing its values."""
from dataclasses import dataclass
from hashlib import sha256
from random import Random

from .design import Quartet, ROOT

LAYOUTS = 12
ADDRESSES = (0, 18, 36, 54)


@dataclass(frozen=True)
class Question:
    q: Quartet
    pages: tuple[int, int]
    # For each archive in fixed assignment order, which row has that archive?
    row_index: tuple[int, ...]


def panel(i):
    if type(i) is not int or i not in range(LAYOUTS):
        raise ValueError("layout")
    seed = f"count-invariant-v1/{ROOT}/{i}".encode()
    rng = Random(int.from_bytes(sha256(seed).digest(), "big"))
    noise = rng.getrandbits(32)
    order = tuple(rng.sample(range(4), 4))
    slots = rng.sample(ADDRESSES, 4)
    names = bytes(rng.sample(range(48, 80), 32))
    keys = [names[p:p+8] for p in range(0, 32, 8)]
    x = bytearray(rng.randrange(48) for _ in range(1264))
    for page, key in zip(slots, keys, strict=True):
        x[16 * page:16 * page + 8] = key
    # A0 has bit a, A1 its complement. B0 has bit b, B1 its complement.
    archives = []
    for ab in range(4):
        for j, page in enumerate(slots):
            bit = ab // 2 if j < 2 else ab % 2
            x[16 * page + 15] = 80 + (bit ^ (j % 2))
        archives.append(bytes(x))
    questions = []
    for k in range(4):
        left, right = k // 2, 2 + k % 2
        query = keys[left] + keys[right] + bytes(32)
        # Assignments are XOR permutations, which are self-inverse.
        indices = tuple(ab ^ k for ab in range(4))
        rows = tuple(archives[idx] + query for idx in indices)
        q = Quartet(rows, order, noise)
        pages = tuple(sorted((slots[left], slots[right])))
        questions.append(Question(q, pages, indices))
    return tuple(questions)


def inventory():
    keys = [item.q.digest() for i in range(LAYOUTS) for item in panel(i)]
    if len(set(keys)) != LAYOUTS * 4:
        raise ValueError("repeated question")
    return sha256("".join(keys).encode()).hexdigest()
