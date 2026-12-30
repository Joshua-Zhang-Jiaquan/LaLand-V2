"""Pair each batch ID with the same sealed documents, choices and observed block sums."""

from dataclasses import asdict
import math

from data import check
from direct_match import decisions, text
from shared_dev import protocol as p

WIDTHS = (4096, 16384)


def mixed(row):
    check(
        len(row) == 8 and all(type(flag) is decisions.Choice for flag in row),
        "wrong suffix inventory",
    )
    return any(len(set(c)) != 1 for c in zip(*(flag.codes() for flag in row), strict=True))


def inventory(flags, prior):
    check(set(flags) == set(WIDTHS) and all(len(x) == 256 for x in flags.values()), "wrong panels")
    result = {}
    for n, group in flags.items():
        ids = [i for i, row in enumerate(group) if mixed(row)]
        actions = decisions.counts([f for row in group for f in row])
        ref = prior[str(n)]
        check(actions["joint"] == ref["accepted_blocks"], "inconsistent joint count")
        delta = ref["full"]["contrasts"]["joint_minus_lexical_neural"]["estimate"]
        result[str(n)] = dict(
            actions=actions,
            mixed_documents=len(ids),
            paired_batches=len({i // 2 for i in ids}),
            joint_observed=delta,
            upper_penalty={
                k: delta + actions["additional_" + k] * 4 * math.log(2) / 65536
                for k in ("local", "singleton")
            },
        )
    return result


def slots(flags, k):
    check(type(k) is int and 0 <= k < 128, "invalid unit")
    return [(n, i) for n in WIDTHS for i in (2 * k, 2 * k + 1) if mixed(flags[n][i])]


def stamp(native, protected, flags, k):
    return p.digest(
        [
            [n, i, native[str(n)][i], protected[str(n)][i], [asdict(x) for x in flags[n][i]]]
            for n in WIDTHS
            for i in (2 * k, 2 * k + 1)
        ]
    )


def check_unit(native, protected, flags, k, row):
    calls = slots(flags, k)
    check(
        type(row) is dict
        and set(row) == {"unit", "stamp", "values", "max_error"}
        and type(row["unit"]) is int
        and row["unit"] == k
        and row["stamp"] == stamp(native, protected, flags, k)
        and type(row["max_error"]) is float
        and 0 <= row["max_error"] <= 1e-7
        and type(row["values"]) is list
        and len(row["values"]) == len(calls),
        "unmatched observations",
    )
    for (n, i), item in zip(calls, row["values"], strict=True):
        check(
            type(item) is list
            and len(item) == 3
            and type(item[0]) is type(item[1]) is int
            and item[:2] == [n, i],
            "changed document or length",
        )
        _, triggered = text._one(
            native[str(n)][i], protected[str(n)][i], flags[n][i], lambda size, index: item[2], n, i
        )
        check(triggered, "unexpected re-execution")


def measure(native, protected, flags, k, engine):
    values = [[n, i, engine(n, i)] for n, i in slots(flags, k)]
    item = dict(
        unit=k, stamp=stamp(native, protected, flags, k), values=values, max_error=engine.error
    )
    check_unit(native, protected, flags, k, item)
    return item


class Stored:
    def __init__(self, native, protected, flags, rows):
        check(len(rows) == 128, "incomplete batch ledger")
        self.blocks = {}
        self.error = 0.0
        for k, row in enumerate(rows):
            check_unit(native, protected, flags, k, row)
            check(row["max_error"] >= self.error, "inconsistent replay error")
            self.error = row["max_error"]
            for n, i, values in row["values"]:
                check((n, i) not in self.blocks, "duplicate mixed document")
                self.blocks[n, i] = values
        self.batches = len({(n, i // 2) for n, i in self.blocks})

    def __call__(self, n, i):
        check((n, i) in self.blocks, "unexpected mixed-document request")
        return self.blocks.pop((n, i))

    def summary(self):
        check(not self.blocks and math.isfinite(self.error), "unconsumed matched values")
        k = self.batches
        return dict(
            matched_parent_batches=k,
            route_documents=4 * k,
            route_blocks=32 * k,
            document_totals_checked=12 * k,
            max_document_error=self.error,
        )
