"""Two 16-ID pages and one fixed equality rule. No dataset access."""
from dataclasses import dataclass
from hashlib import sha256
from random import Random

ARMS = ("P1", "P2", "D1", "D2")
LENGTHS = (640, 1280)
LABELS = (91, 90, 90, 91)
PAGES = (0, 18)
EDITS = tuple(page * 16 + 15 for page in PAGES)
UPDATES = 192
FAMILIES = 24
ROOT = 42


def modes(arm):
    if arm not in ARMS:
        raise ValueError("arm")
    extra = ("no_feedback",) if arm.endswith("2") else ()
    return ("intact", "no_linear", "no_sparse", "no_memory") + extra


@dataclass(frozen=True)
class Quartet:
    rows: tuple[bytes, ...]   # 00, 01, 10, 11. Last block holds fillers.
    order: tuple[int, ...]
    noise: int

    def digest(self):
        return sha256(b"".join(self.rows) + bytes(self.order)
                      + self.noise.to_bytes(4, "big")).hexdigest()


def quartet(fit, family, length):
    if (type(fit) is not bool or type(family) is not int
            or family not in range(UPDATES if fit else FAMILIES)
            or type(length) is not int or length not in LENGTHS
            or (fit and length != LENGTHS[0])):
        raise ValueError("unregistered family")
    key = f"tiny-equality-v1/{ROOT}/{int(fit)}/{family}".encode()
    rng = Random(int.from_bytes(sha256(key).digest(), "big"))
    noise = rng.getrandbits(32)
    a, b = rng.sample((0, 1), 2)
    order = tuple(rng.sample(range(4), 4))
    keys = bytes(rng.sample(range(48, 80), 16))
    x = bytearray(rng.randrange(48) for _ in range(length - 16))
    for position, index in zip(PAGES, (a, b)):
        start = 16 * position
        x[start:start + 8] = keys[8 * index:8 * index + 8]
    x += keys + bytes(32)
    rows = []
    for i in range(4):
        x[EDITS[0]], x[EDITS[1]] = 80 + i // 2, 80 + i % 2
        rows.append(bytes(x))
    return Quartet(tuple(rows), order, noise)


def inventory():
    """Bind both lengths and fitting rows. Reject duplicate backgrounds and noise."""
    identities = [
        quartet(fit, i, length)
        for fit in (True, False)
        for i in range(UPDATES if fit else FAMILIES)
        for length in (LENGTHS[:1] if fit else LENGTHS)
    ]
    unique = UPDATES + FAMILIES
    if (len({q.rows[0][:624] for q in identities}) != unique
            or len({q.noise for q in identities}) != unique):
        raise ValueError("unexpected background or noise reuse")
    return sha256("".join(q.digest() for q in identities).encode()).hexdigest()
