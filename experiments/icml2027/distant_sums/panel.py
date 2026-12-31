"""Generate matched prompts from the unsealed language-development backgrounds only."""

from dataclasses import dataclass
import hashlib
from itertools import combinations, product
import json
import random

import numpy as np

VERSION = "distant-sums-dev-v1"
SPANS = (16384, 65536, 131072, 262144, 524288)
LANGUAGES = ("english", "chinese")
PER_LANGUAGE = 20
DIGITS = tuple(range(15, 25))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def fingerprint(obj):
    raw = json.dumps(
        obj, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    return hashlib.sha256(raw).hexdigest()


def _tokens_hash(row):
    return hashlib.sha256(np.ascontiguousarray(row, dtype="<u4")).hexdigest()


def _combinations(carry):
    # A four-way choice that varies on *both* axes. None of the possible first
    # answer digits can be copied from either of the 16-token evidence pages.
    result = []
    for a, b in product(combinations(range(1, 10), 2), repeat=2):
        leading = {x + y + carry for x, y in product(a, b)}
        if max(leading) < 10 and len(leading) == 4 and leading.isdisjoint(a + b):
            result.append((a, b, tuple(sorted(leading))))
    return result


_PAIRS = tuple(_combinations(c) for c in (0, 1))


def _values(rng, carry):
    a, b, leading = rng.choice(_PAIRS[carry])
    rest = sorted(set(range(10)) - set(leading))
    tails = [10 * i + j for i, j in product(rest, repeat=2)]
    choices = [(i, j) for i, j in product(tails, repeat=2) if (i + j) // 100 == carry]
    check(choices, "no suitable operand tails")
    i, j = rng.choice(choices)
    return [100 * x + i for x in rng.sample(a, 2)], [
        100 * y + j for y in rng.sample(b, 2)
    ]


@dataclass(frozen=True)
class Family:
    language: str
    index: int
    span: int
    positions: tuple
    carry: int
    prefixes: np.ndarray
    labels: tuple

    def pin(self):
        return fingerprint(
            dict(
                version=VERSION,
                language=self.language,
                index=self.index,
                span=self.span,
                carry=self.carry,
                positions=self.positions,
                prefixes=_tokens_hash(self.prefixes),
                labels=self.labels,
            )
        )


def digits(value):
    return tuple(DIGITS[int(t)] for t in str(value))


def family(doc, span, language, index):
    check(
        type(span) is int
        and span in SPANS
        and language in LANGUAGES
        and type(index) is int
        and 0 <= index < PER_LANGUAGE,
        "development family",
    )
    check(
        doc.ndim == 1 and len(doc) >= span and doc.dtype.kind in "iu",
        "short background",
    )
    # Keep the opening 16K shared with the original development protocol.
    base = np.ascontiguousarray(doc[: span - 32], dtype="<u4")
    check(int(base.max()) < 248070, "invalid text ID")
    d = LANGUAGES.index(language)
    rng = random.Random(20270131 + 100 * d + index)
    carry = (index // 2 + d) % 2
    xs, ys = _values(rng, carry)
    # Twenty families per language. Each operand spans all ten depth bins
    # twice, across the distant half of the history. Half reverse time order.
    bin_x = (3 * index + 2 * d) % 10
    pos = tuple(
        128 * int((b + 0.5) / 10 * (span // 256 - 2)) for b in (bin_x, (bin_x + 5) % 10)
    )
    check(
        min(pos) >= 128 and span - 48 - max(pos) - 16 > span // 2, "short evidence gap"
    )
    # Use ordinary byte-BPE tokens absent from the background for the lookup
    # key. The eight identities are unrelated to the sum and shared by all four
    # prompts. This isolates use of two retrieved pages from lexical search.
    used = set(np.unique(base).tolist())
    key = []
    for _ in range(512):
        if len(key) == 8:
            break
        token = rng.randrange(1000, 240000)
        if token not in used and token not in key:
            key.append(token)
    check(len(key) == 8, "insufficient unused token IDs")
    # Tokenization matches the x+y linked training template, including the
    # final equals. No label, task ID, page hint or answer is passed to a reader.
    prompt = (
        [198, 44712, 830, 41590, 364, 220] if not d else [198, 97792, 830, 41590, 4960]
    )
    query = prompt + key + [283]
    rows = np.tile(base, (4, 1))
    rows[:, -16:] = 198
    rows[:, -len(query) :] = query
    labels = []
    for i, (x, y) in enumerate(product(xs, ys)):
        labels.append(digits(x + y))
        for start, name, value in zip(pos, (830, 374), (x, y), strict=True):
            rows[i, start : start + 16] = [
                *key,
                name,
                28,
                *digits(value),
                198,
                198,
                198,
            ]
    possible = {v[0] for v in labels}
    check(len(possible) == 4 and len({v[1:] for v in labels}) == 1, "unmatched labels")
    check(
        all(
            possible.isdisjoint(rows[:, p : p + 16].reshape(-1))
            for p in (*pos, span - 48)
        ),
        "answer digit leaks into evidence",
    )
    check(np.all(rows[:, -4096:] == rows[0, -4096:]), "nearby query changed")
    rows.flags.writeable = False
    return Family(language, index, span, pos, carry, rows, tuple(labels))


def families(pilot, span):
    """The only allowed inputs are the published pilot and long-dev releases."""
    from data import Bundle, TOKENIZER, sha
    from evaluation.development import LONG_DEV, language_indices, panel
    from tokenizers import Tokenizer

    check(type(span) is int and span in SPANS, "unknown span")
    path = pilot.parent / "hl-next16/raw/tokenizer.json"
    check(sha(path) == TOKENIZER, "wrong tokenizer")
    tokenizer = Tokenizer.from_file(str(path))
    for text, ids in [
        ("0123456789", list(DIGITS)),
        ("\nCompute x+y for ", [198, 44712, 830, 41590, 364, 220]),
        ("\n计算 x+y：", [198, 97792, 830, 41590, 4960]),
        (" =", [283]),
        (" x=123\n", [830, 28, 16, 17, 18, 198]),
        (" y=789\n", [374, 28, 22, 23, 24, 198]),
    ]:
        check(
            tokenizer.encode(text, add_special_tokens=False).ids == ids,
            "tokenizer mismatch",
        )
    if span == SPANS[0]:
        docs = panel(pilot)
    else:
        path = pilot / "long-dev"
        check(sha(path / "release.json") == LONG_DEV, "wrong development background")
        batch = Bundle(path)
        indices = language_indices(batch.rows)
    for d, language in enumerate(LANGUAGES):
        for j in range(PER_LANGUAGE):
            doc = docs[d, j] if span == SPANS[0] else batch.x[indices[d][j]]
            yield family(doc, span, language, j)


def commitment(pilot, span):
    return fingerprint([f.pin() for f in families(pilot, span)])
