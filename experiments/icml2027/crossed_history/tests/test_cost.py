"""Generated checks that load the ledger alone, avoiding numerical package imports."""

from copy import deepcopy
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import unittest


spec = spec_from_file_location("history_cost", Path(__file__).resolve().parents[1] / "cost.py")
cost = module_from_spec(spec)
spec.loader.exec_module(cost)


def fixture():
    rows = []
    for i in range(64):
        times = {k: [i + j + 1, (i + 1) / 64] for j, k in enumerate(
            ("capture", "copy", "source", "lexical", "shared", "L", "Z", "U", "A", "P"))}
        work = dict(unique=90 + i, known=(90 + i) * 256, lexical=i * 24,
                    copy=dict(exact=100, short=120, empty=36, ambiguous=i))
        gates = {}
        for k in "LZUAP":
            full = k in "AP"
            gates[k] = dict(digest=f"{i:064x}", rows=0 if full else 100 + i,
                            all_words=(90 + i - 62) * 256, old_words=0 if full else 4 * (100 + i),
                            all_mass=12 + i / 32, old_mass=0 if full else 2 + i / 64,
                            columns=16384 if full else 4096, compared=full and i == 0)
        rows.append(dict(index=i, times=times, work=work, gates=gates))
    return rows


class Cost(unittest.TestCase):
    def setUp(self):
        self.rows = fixture()

    def test_totals_medians_and_disclosure(self):
        before = deepcopy(self.rows)
        r = cost.summarize(self.rows)
        self.assertEqual(before, self.rows)
        self.assertEqual((r["documents"], r["targets"]), (64, 16384))
        self.assertEqual(r["times"]["capture"]["wall"], dict(total=2080, median=32.5))
        self.assertEqual(r["times"]["P"]["cpu"], dict(total=32.5, median=32.5 / 64))
        self.assertEqual(r["work"]["unique"], dict(total=7776, median=121.5))
        self.assertEqual(r["work"]["known"]["total"], 7776 * 256)
        self.assertEqual(r["work"]["lexical"]["total"], 24 * 2016)
        self.assertEqual(r["work"]["copy"], dict(exact=6400, short=7680, empty=2304, ambiguous=2016))
        local = r["gates"]["L"]
        self.assertEqual(local, r["gates"]["U"])
        self.assertEqual(local["rows"], 8416)
        self.assertEqual(local["old_words"], 33664)
        self.assertEqual(local["mean_old_mass"], (2 + 31.5 / 64) / 256)
        self.assertEqual(local["mean_all_mass"], (12 + 31.5 / 32) / 256)
        self.assertEqual(r["gates"]["P"]["comparisons"], 1)
        self.assertEqual(r["gates"]["A"]["old_words"], 0)
        blob = json.dumps(r, allow_nan=False, sort_keys=True)
        self.assertNotIn("digest", blob)
        self.assertNotIn("index", blob)
        self.assertNotRegex(blob, "[0-9a-f]{64}")
        text = cost.render(r)
        self.assertEqual(text, cost.render(json.loads(blob)))
        self.assertIn("33,664", text)
        self.assertIn("1,347,420,160", text)
        self.assertIn("contention", text)

    def test_dimensions(self):
        r = cost.summarize(self.rows)["memory"]
        a, b = r["local"], r["archived"]
        self.assertEqual(a["bf16"], 5 << 20)
        self.assertEqual(b["bf16"], 20 << 20)
        self.assertEqual(a["earlier_bf16"], 0)
        self.assertEqual(b["earlier_bf16"], 15 << 20)
        self.assertEqual(a["earlier_ids"], 48 << 10)
        self.assertEqual(b["expanded"], 40 << 20)
        self.assertEqual(a["address_cells"], 1056768)
        self.assertEqual(b["opportunity_cells"], 4194304)
        self.assertEqual(b["visible_positions"], 4161408)
        self.assertEqual(a["visible_positions"], 256 * (3840 + 4095) // 2)
        self.assertEqual(b["similarity_macs"], 5389680640)

    def reject(self, path, value):
        row = deepcopy(self.rows[0])
        slot = row
        for k in path[:-1]:
            slot = slot[k]
        slot[path[-1]] = value
        with self.subTest(path=path, value=value), self.assertRaises(ValueError):
            cost.summarize([row, *self.rows[1:]])

    def test_order_schema_and_clocks(self):
        for bad in (self.rows[:-1], self.rows[::-1], self.rows + self.rows[:1]):
            with self.assertRaises(ValueError):
                cost.summarize(bad)
        self.reject(("index",), False)
        self.reject(("times",), {})
        self.reject(("gates",), {})
        for v in ([1], [1, 0], [False, 2], [-1, 1], [1, float("nan")], [float("inf"), 2]):
            self.reject(("times", "Z"), v)
        self.reject(("work", "known"), 256 * 90 + 1)
        self.reject(("work", "known"), 256)
        self.reject(("work", "unique"), 16384)
        self.reject(("work", "lexical"), 24 * 256 + 1)
        self.reject(("work", "copy", "short"), 0)
        self.reject(("work", "copy", "ambiguous"), 257)

    def test_highest_possible_vocabulary(self):
        r = self.rows[0]
        n = sum(range(16128, 16384))
        r["work"].update(unique=16383, known=n, lexical=6144)
        for gate in r["gates"].values():
            gate["all_words"] = n - 256 * 62
        cost.summarize(self.rows)
        self.reject(("work", "known"), n - 1)

    def test_empty_remainder(self):
        for row in self.rows:
            row["work"].update(unique=62, known=62 * 256)
            for gate in row["gates"].values():
                gate.update(rows=0, all_words=0, old_words=0, all_mass=0., old_mass=0.)
        result = cost.summarize(self.rows)
        self.assertTrue(all(g["mean_old_mass"] == g["mean_all_mass"] == 0.
                            for g in result["gates"].values()))
        self.assertIn("0.00000000", cost.render(result))
        self.reject(("gates", "A", "all_mass"), .01)

    def test_support_and_witnesses(self):
        for key, value in (("digest", "z" * 64), ("columns", 4096), ("compared", False),
                           ("rows", 1), ("old_words", 1), ("old_mass", 1.),
                           ("all_words", 0), ("all_mass", 260.)):
            self.reject(("gates", "A", key), value)
        self.reject(("gates", "P", "compared"), 1)
        self.reject(("gates", "L", "compared"), True)
        self.reject(("gates", "U", "digest"), "a" * 64)
        self.reject(("gates", "Z", "old_mass"), 1.)
        for key, value in (("rows", 0), ("old_words", 2), ("old_mass", 0.),
                           ("old_mass", 13.), ("old_mass", float("nan"))):
            r = deepcopy(self.rows[0])
            for k in "LZU":
                r["gates"][k][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                cost.summarize([r, *self.rows[1:]])


if __name__ == "__main__":
    unittest.main()
