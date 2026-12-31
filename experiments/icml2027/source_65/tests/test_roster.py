import unittest
from dataclasses import replace

from source_65.roster import choose, options, rank


def picks(index):
    row = dict(
        domain="en",
        task="plain",
        answers=[],
        annotations=[],
        hash=f"{index+100:064x}",
        members=[
            dict(
                source="en_source",
                take=65536,
                doc=str(index) + "-" + str(i),
                hash=f"{index*2+i:064x}",
                prefix=f"{index*2+i+1000:064x}",
            )
            for i in range(2)
        ],
    )
    return options(10883, index, dict(width=131072, dev=None, tokens="f" * 64), row)


class TestRoster(unittest.TestCase):
    def test_one_member_and_even_cap(self):
        for n, count in ((3, 2), (22, 22), (33, 32), (39, 32)):
            allrows = [v for i in range(n) for v in picks(i)]
            actual = choose(allrows)
            self.assertEqual(len(actual), count)
            self.assertEqual(actual, choose(allrows[::-1]))
            self.assertEqual(len({x.row for x in actual}), count)
            for x in actual:
                self.assertEqual(x.score, min(rank(10883, x.row, i) for i in range(2)))
                self.assertEqual(x.end - x.begin, 65536)

    def test_reject_shared_sources(self):
        a, b = picks(1)[0], picks(2)[0]
        for key in ("prefix", "doc", "content", "row_hash"):
            with self.assertRaisesRegex(ValueError, "duplicate"):
                choose([a, replace(b, **{key: getattr(a, key)})])

    def test_shuffled_ordinary_rows(self):
        from source_65.roster import ordered_rows

        group = [dict(task="plain")] * 12 + [dict(task="linked")] * 4
        self.assertEqual(list(ordered_rows(group + group[::-1])), group + group[::-1])
        for x in (group[:-1], [group[0]] * 16):
            with self.assertRaises(ValueError):
                list(ordered_rows(x))
