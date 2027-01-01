"""Generator invariants and corruptions only. No fitted model or neural forward."""

from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch

from equality_probe import design
from scattered_values import EXPECTED, VIEWS, inventory, panel, train
from scattered_values import audit


def replace_byte(row, j, token):
    out = bytearray(row)
    out[j] = token
    return bytes(out)


def alter(q, j):
    rows = list(q.rows)
    rows[1] = replace_byte(rows[1], j, rows[1][j] ^ 1)
    return replace(q, rows=tuple(rows))


class TestInventory(TestCase):
    def test_registered_inputs(self):
        self.assertEqual(inventory(), EXPECTED)

    def test_training_balanced_independent_swaps(self):
        offsets = []
        for i in range(192):
            source, q = design.quartet(True, i, 640), train(i)
            self.assertIs(type(q), design.Quartet)
            self.assertEqual((q.order, q.noise), (source.order, source.noise))
            slots = []
            for p in (0, 18):
                start = 16*p
                pages = [r[start:start+16] for r in q.rows]
                slots.append(pages[0].index(80))
                for row, original in zip(pages, source.rows):
                    self.assertTrue(sorted(row) == sorted(original[start:start+16]))
                    self.assertTrue(row[:8] == original[start:start+8])
            offsets.append(tuple(slots))
        self.assertTrue(any(a == b for a, b in offsets))
        self.assertTrue(any(a != b for a, b in offsets))
        self.assertTrue(all(set(c) == set(range(8, 16)) for c in zip(*offsets)))

    def test_training_corruption(self):
        q = train(2)
        for bad in (alter(q, 32), alter(q, -1), alter(q, -45),
                    replace(q, order=q.order[::-1]), replace(q, noise=q.noise+1),
                    replace(q, rows=q.rows[::-1]), replace(q, order=(1, 1, 2, 3))):
            with self.assertRaises(ValueError):
                audit.training(2, bad)

    def test_query_only_after_history_and_permutation(self):
        q = train(0)
        with patch.object(audit, "direct", wraps=audit.direct) as oracle:
            first = audit._pages(q, 640, 81)
            self.assertTrue([c.args[0] for c in oracle.call_args_list]
                            == [q.rows[j][:640] for j in q.order])
        reverse = replace(q, order=q.order[::-1])
        self.assertTrue(first == audit._pages(reverse, 640, 81))
        with patch.object(audit, "direct", return_value=(0, 1)):
            with self.assertRaises(ValueError):
                audit.training(0, q)
            # The generator itself never looks at retrieval results.
            self.assertTrue(train(0) == q)

    def test_archive_binding_and_view_failures(self):
        views = {name: panel(0, name) for name in VIEWS}
        q = views["split"][2]
        for bad in (replace(q, pages=(0, 1)), replace(q, q=alter(q.q, 20)),
                    replace(q, q=alter(q.q, -47)), replace(q, row_index=q.row_index[::-1])):
            changed = list(views["split"])
            changed[2] = bad
            with self.assertRaises(ValueError):
                audit.layout(dict(views, split=tuple(changed)))
        for name, changed in (("split", views["common"]), ("common", views["fresh"]),
                              ("unseen", views["fresh"]), ("distractors", views["fresh"]),
                              ("fresh", panel(1, "fresh"))):
            with self.assertRaises(ValueError):
                audit.layout({**views, name: changed})

    def test_reuse_and_boundaries(self):
        with patch.object(audit, "train", return_value=train(0)), \
             patch.object(audit, "training", return_value=None), self.assertRaises(ValueError):
            audit.commitment()
        for i in (True, 1., -1, 192):
            with self.assertRaises(ValueError):
                train(i)
        for i in (True, 1., -1, 12):
            with self.assertRaises(ValueError):
                panel(i, "fresh")
        with self.assertRaises(ValueError):
            panel(0, "other")
