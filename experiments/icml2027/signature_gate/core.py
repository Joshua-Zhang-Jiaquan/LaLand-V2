"""Exact comparison of frozen overlap signatures. No token, label or task reaches the gate."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from itertools import groupby

HALF = Fraction(1, 2)
RULES = ("affine", "lookup")
LENGTHS = (4096, 16384)
ROWS = 3072
PER_ROW = 16
FIT_SIZE = 1024 * 16 + 3072 * 8
MAX_WEIGHT = 10000 * 10**6


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def vector(x):
    require(
        len(x) == 16 and all(type(k) is int and 0 <= k <= 16 for k in x) and x[-1] <= 1,
        "wrong overlap features",
    )
    return bytes(x)


def complete(ids):
    require(
        len(ids) == 4 and all(type(k) is int and -1 <= k < 248070 for k in ids),
        "invalid original proposals",
    )
    return min(ids) >= 0


def count(rows):
    """Count observations and distinct supporting FIT rows. Preserve repeated observations."""
    require(0 < len(rows) <= FIT_SIZE, "invalid fit size")
    positives = Counter()
    totals = Counter()
    documents = defaultdict(set)
    for key, positive, doc in rows:
        require(
            type(key) is bytes
            and key == vector(key)
            and type(positive) is bool
            and type(doc) is int
            and 0 <= doc < 4096,
            "invalid observation",
        )
        totals[key] += 1
        positives[key] += int(positive)
        documents[key].add(doc)
    records = [[k.hex(), positives[k], totals[k], len(documents[k])] for k in sorted(totals)]
    # A separate sort-and-group pass checks each count, including support by row.
    other = []
    for key, group in groupby(sorted(rows), lambda r: r[0]):
        values = list(group)
        other.append(
            [key.hex(), sum(r[1] for r in values), len(values), len(set(r[2] for r in values))]
        )
    require(other == records, "fit counts disagree")
    return records


@dataclass(frozen=True)
class Scores:
    affine: int
    lookup: Fraction
    support: int


class Model:
    """The score sees a 16-byte overlap vector and whether all four slots have proposals."""

    def __init__(self, weights, records):
        require(
            type(weights) is list
            and len(weights) == 17
            and all(type(k) is int and abs(k) <= MAX_WEIGHT for k in weights),
            "invalid affine rule",
        )
        self.weights = tuple(weights)
        self.table = {}
        previous = ""
        size = 0
        for h, p, n, d in records:
            require(
                type(h) is str
                and len(h) == 32
                and h > previous
                and all(type(k) is int for k in (p, n, d))
                and 0 <= p <= n
                and 1 <= d <= min(n, 4096)
                and n <= 16 * d,
                "wrong signature counts",
            )
            key = bytes.fromhex(h)
            require(key.hex() == h and vector(key) == key, "invalid signature")
            self.table[key] = (p, n, d)
            size += n
            previous = h
        require(0 < size <= FIT_SIZE, "wrong lookup size")

    def score(self, key, eligible):
        require(
            type(key) is bytes and vector(key) == key and type(eligible) is bool,
            "wrong decision input",
        )
        if not eligible:
            return None
        p, n, d = self.table.get(key, (0, 0, 0))
        value = self.weights[0] + sum(x * w for x, w in zip(key, self.weights[1:], strict=True))
        return Scores(value, Fraction(p + 1, n + 2), d)


@dataclass(frozen=True)
class Cutoff:
    affine: int
    lookup: Fraction

    def __post_init__(self):
        require(
            type(self.affine) is int
            and self.affine >= 0
            and type(self.lookup) is Fraction
            and HALF <= self.lookup < 1,
            "bad calibration threshold",
        )

    def public_counts(self):
        return dict(affine_above_neutral=self.affine > 0, lookup_above_neutral=self.lookup > HALF)

    def save(self):
        return dict(affine=self.affine, lookup=[self.lookup.numerator, self.lookup.denominator])

    @classmethod
    def load(cls, v):
        require(
            set(v) == set(RULES)
            and type(v["lookup"]) is list
            and len(v["lookup"]) == 2
            and all(type(x) is int and x > 0 for x in v["lookup"]),
            "wrong rational threshold",
        )
        c = cls(v["affine"], Fraction(*v["lookup"]))
        require(c.save() == v, "noncanonical threshold")
        return c

    def choose(self, s):
        if s is None:
            return False, False
        accept = s.lookup > self.lookup
        require(
            accept
            == (
                s.lookup.numerator * self.lookup.denominator
                > self.lookup.numerator * s.lookup.denominator
            )
            and (s.support > 0 or (not accept and s.lookup == HALF)),
            "incorrect comparison",
        )
        return s.affine > self.affine, accept


def calibrate(scores):
    """Take the third highest eligible maximum, with ties assigned to fallback."""
    require(
        len(scores) == ROWS and all(len(doc) == PER_ROW for doc in scores),
        "ordinary calibration count",
    )
    result = {}
    stats = {}
    for rule, neutral in (("affine", 0), ("lookup", HALF)):
        maxima = [
            max((getattr(z, rule) for z in doc if z is not None), default=None) for doc in scores
        ]
        active = [x for x in maxima if x is not None]
        require(len(active) >= 3, "too few eligible calibration documents")
        third = sorted(active, reverse=True)[2]
        cutoff = max(neutral, third)
        above = sum(x > cutoff for x in active)
        tied = sum(x == cutoff for x in active)
        require(above <= 2 and (cutoff == neutral or above + tied >= 3), "wrong strict rank")
        result[rule] = cutoff
        stats[rule] = dict(
            eligible=len(active), above=above, tied=tied, above_neutral=cutoff > neutral
        )
    gate = Cutoff(**result)
    for j, rule in enumerate(RULES):
        require(
            sum(any(gate.choose(z)[j] for z in doc) for doc in scores) == stats[rule]["above"],
            "document threshold replay",
        )
    return gate, stats


def signs(key, s, model, gate):
    """Recompute both strict comparisons from the original counts and integer logit."""
    if s is None:
        require(gate.choose(s) == (False, False), "incomplete proposal accepted")
        return -2, -2
    p, n, docs = model.table.get(key, (0, 0, 0))
    num, den = p + 1, n + 2
    affine = model.weights[0]
    for j in range(15, -1, -1):
        affine += model.weights[j + 1] * key[j]
    require(
        s.support == docs
        and s.lookup.numerator * den == s.lookup.denominator * num
        and s.affine == affine,
        "independent score mismatch",
    )
    margins = affine - gate.affine, num * gate.lookup.denominator - den * gate.lookup.numerator
    require(tuple(v > 0 for v in margins) == gate.choose(s), "strict activation mismatch")
    return tuple((x > 0) - (x < 0) for x in margins)


def replay_ordinary(panel, keys, model, gate):
    """Check eligibility, ties and activated rows without sorting scores or ratios."""
    require(len(panel) == ROWS and len(keys) == ROWS * PER_ROW, "wrong document inventory")
    out = {}
    signs_by_row = []
    for d, doc in enumerate(panel):
        require(len(doc) == PER_ROW, "wrong row width")
        states = [signs(keys[PER_ROW * d + i], z, model, gate) for i, z in enumerate(doc)]
        signs_by_row.append(tuple(max(row) for row in zip(*states, strict=True)))
    for j, rule in enumerate(RULES):
        vals = [q[j] for q in signs_by_row]
        out[rule] = dict(
            eligible=ROWS - vals.count(-2),
            above=vals.count(1),
            tied=vals.count(0),
            above_neutral=(
                gate.affine > 0 if j == 0 else 2 * gate.lookup.numerator > gate.lookup.denominator
            ),
        )
    return out
