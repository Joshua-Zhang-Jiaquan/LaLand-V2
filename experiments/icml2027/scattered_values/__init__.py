"""Synthetic visible prefixes with assignment-independent value positions."""

from hashlib import sha256
from random import Random

from equality_probe import binding, design

VIEWS = ("fresh", "common", "split", "unseen", "distractors")
EXPECTED = "0d2b4a1c02cb9b06c2c9483f1e585375c2e129ee30cfbc82e06707219f86579a"


def _random(namespace, i):
    return Random(int.from_bytes(sha256(f"{namespace}/42/{i}".encode()).digest(), "big"))


def train(i):
    """Preserve the original generator's keys, labels, noise and shuffled row order."""
    base = design.quartet(True, i, 640)
    rng = _random("scattered-train-v1", i)
    locations = [(16*p+15, 16*p+rng.randrange(8, 16)) for p in design.PAGES]
    rows = []
    for raw in base.rows:
        row = bytearray(raw)
        for end, slot in locations:
            row[end], row[slot] = row[slot], row[end]
        rows.append(bytes(row))
    return design.Quartet(tuple(rows), base.order, base.noise)


def panel(i, view):
    """One of five matched views of four immutable counterfactual archives."""
    if type(i) is not int or i not in range(12) or type(view) is not str or view not in VIEWS:
        raise ValueError("unregistered layout or view")
    rng = _random("scattered-layout-v1", i)
    shift = rng.randrange(1, 16)
    pages = [p + ((shift >> j) & 1) for j, p in enumerate(binding.ADDRESSES)]
    rng.shuffle(pages)
    names = bytes(rng.sample(range(48, 80), 32))
    keys = [names[j:j+8] for j in range(0, 32, 8)]
    background = bytearray(rng.randrange(48) for _ in range(1264))
    order = tuple(rng.sample(range(4), 4))
    noise = rng.getrandbits(32)
    common = [rng.randrange(8, 15)]*4
    split = rng.sample((8, 10, 12, 14), 4)
    offsets = {"common": common, "split": split}.get(view, [15]*4)
    for p, key in zip(pages, keys, strict=True):
        start = 16*p
        background[start:start+8] = key
        a, b = rng.sample(range(8, 15), 2)
        if view == "distractors":
            background[start+a], background[start+b] = 80, 81

    archives = []
    first = 82 if view == "unseen" else 80
    for x, y in ((0, 0), (0, 1), (1, 0), (1, 1)):
        row = background.copy()
        for p, slot, bit in zip(pages, offsets, (x, 1-x, y, 1-y), strict=True):
            a, b = 16*p+slot, 16*p+15
            row[b] = first+bit
            row[a], row[b] = row[b], row[a]
        archives.append(bytes(row))
    questions = []
    for k, (left, right) in enumerate(((0, 2), (0, 3), (1, 2), (1, 3))):
        perm = tuple(j ^ k for j in range(4))
        suffix = keys[left]+keys[right]+bytes(32)
        q = design.Quartet(tuple(archives[j]+suffix for j in perm), order, noise)
        questions.append(binding.Question(q, tuple(sorted((pages[left], pages[right]))), perm))
    return tuple(questions)


def inventory():
    """Verify all generated inputs and return the registered aggregate commitment."""
    from .audit import commitment
    result = commitment()
    if result != EXPECTED:
        raise ValueError("scattered inventory changed")
    return result
