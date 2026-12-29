"""Independent scalar Philox4x32-10 and a complete placement census for the tested rows."""

from functools import lru_cache
from hashlib import sha256
from random import Random
from statistics import NormalDist
from struct import pack, unpack

from data import check
from confirmation_schedule import plan
from . import protocol as p

MASK = 0xFFFFFFFF
KEY = 0x4C614C616E445632


def block(subsequence, group, key=KEY):
    """Use unbounded Python products followed by exact 32-bit lane extraction."""
    a, b, c, d = group & MASK, group >> 32, subsequence & MASK, subsequence >> 32
    k, l = key & MASK, key >> 32
    for _ in range(10):
        h0, l0 = divmod(a * 0xD2511F53, 2**32)
        h1, l1 = divmod(c * 0xCD9E8D57, 2**32)
        a, b, c, d = h1 ^ b ^ k, l1, h0 ^ d ^ l, l0
        k, l = (k + 0x9E3779B9) & MASK, (l + 0xBB67AE85) & MASK
    return a, b, c, d


def words(subsequence, offset, groups=p.GROUPS):
    return [word for i in range(offset, offset + groups) for word in block(subsequence, i)]


def normal(word):
    """Round the original uniform to FP32, then invert in FP64 on the CPU."""

    def f32(x):
        return unpack("<f", pack("<f", x))[0]

    uniform = f32(f32((word & 0xFFFFFF) + 0.5) * (2.0 / 2**24) - 1)
    limit = f32(0.99999988)
    return NormalDist().inv_cdf((1 + min(limit, max(-limit, uniform))) / 2)


def word_id(values):
    return sha256(pack(f"<{len(values)}I", *values)).hexdigest()


@lru_cache(maxsize=64)
def rows(label, step):
    """Regenerate the complete realized permutation for one release independently."""
    start, width, batch, count = next(t for t in plan.PARTS if t[0] <= step < t[0] + t[3])
    base = (1 << 30) + ((label - 42) << 22)
    rng = Random(base + (1 << 20) + start)
    order = list(range(count))
    rng.shuffle(order)
    for k in range(step - start + 1):
        slots = list(range(batch))
        rng.shuffle(slots)
    ids = [order[k] * batch + j for j in slots]
    corruption = base + (2 << 20) + 64 * step
    noise = base + (3 << 20) + 64 * step
    raw = pack(f"<{6+batch}I", step, start, width, batch, corruption, noise, *ids)
    return start, width, batch, ids, corruption, noise, sha256(raw).hexdigest()


def expected(label, step, rank):
    start, width, batch, ids, mask, latent, address = rows(label, step)
    if batch == 32:
        plain = [i for i, key in enumerate(ids) if key % 4]
        linked = [i for i, key in enumerate(ids) if not key % 4]
        slots = plain[rank :: p.WORLD] + [linked[rank]]
    else:
        slots = list(range(rank, batch, p.WORLD))
    keys = [latent + j for j in slots]
    # Cover the tail of the final full 32-token block.
    offset = width * p.BLOCK_DIM // 4 - p.GROUPS
    return dict(
        seed=label,
        step=step,
        width=width,
        start=start,
        address=address,
        slots=slots,
        physical=[ids[i] for i in slots],
        mask_keys=[mask + i for i in slots],
        latent_keys=keys,
        offset=offset,
        word_sha256=word_id(words(keys[0], offset)),
    )


def guard():
    plan.guard()
    check(
        block(0, 0, 0) == (0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8),
        "Philox reference vector",
    )
    check(
        len(p.CASES) == 18
        and all(
            sorted(slot for i in range(p.WORLD) for slot in expected(seed, step, i)["slots"])
            == list(range(plan.STEPS[step - 1][2]))
            for seed, step in p.CASES
        ),
        "incomplete rank placement",
    )
