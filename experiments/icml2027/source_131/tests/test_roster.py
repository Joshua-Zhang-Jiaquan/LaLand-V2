from dataclasses import replace
import hashlib
import unittest

from source_65.roster import Crop
from source_131 import EXCHANGE, TARGETS, LENGTH, PAGE_SHIFT, SHORT
from source_131.roster import crop, choose


def item(i, domain="math", length=131328):
    return crop(
        Crop(
            "",
            domain,
            11395,
            i,
            524288,
            0,
            length - 65536,
            length,
            length,
            f"doc{i}",
            f"{i:064x}",
            f"{100+i:064x}",
            f"{200+i:064x}",
            "f" * 64,
        )
    )


class TestRoster(unittest.TestCase):
    def test_guard_and_consistent_hash(self):
        self.assertEqual(LENGTH - TARGETS - (EXCHANGE - 1), SHORT + 1)
        self.assertEqual(PAGE_SHIFT, 4096)
        self.assertEqual(item(4).begin, 256)
        self.assertEqual(
            item(4).score, hashlib.sha256(b"source131-42/11395/4/0").hexdigest()
        )
        with self.assertRaises(ValueError):
            item(4, length=131327)
        with self.assertRaises(ValueError):
            crop(replace(item(4), start=11394))

    def test_reserve_prior_and_pair(self):
        old = item(2)
        parents = [
            item(0),
            item(1),
            item(2),
            replace(item(3), prefix=old.prefix),
            item(4, length=262144),
            item(5, "en"),
            item(6, "qa"),
            item(7, "en"),
        ]
        chosen, ex = choose(parents, [old])
        self.assertEqual(ex, {"previous": 2, "reserved_long": 1, "unpaired": 1})
        self.assertEqual([x.domain for x in chosen], ["en", "en", "math", "math"])
        self.assertEqual(set(x.row for x in chosen), {0, 1, 5, 7})
        self.assertEqual(choose(list(reversed(parents)), [old])[0], chosen)

    def test_identity_and_parent_reuse(self):
        x, y, z = item(0), item(1), item(2)
        other = replace(item(4), row=x.row, member=1, row_hash=x.row_hash)
        selected, counts = choose([x, y, z, other, replace(item(3), doc=z.doc)], [])
        self.assertEqual(len(selected), 2)
        self.assertEqual(counts, {"duplicate": 2, "unpaired": 1})
