"""Index arithmetic, route interventions and the actual development read."""

import unittest

from query_timing import check


class Geometry(unittest.TestCase):
    def test_last_label_of_each_span(self):
        for n in (16384, 65536, 131072, 262144, 524288):
            z = n - 32
            self.assertEqual(check.query_span(z), (z - 48, z - 32))
            for i in range(1, 33):
                self.assertEqual(check.query_span(z + i), (z - 16, z))
            self.assertEqual(check.query_span(z + 33), (z + 16, z + 32))

    def test_first_block_has_no_prior_page(self):
        for label in (-1, 0, 1, 32, 33.0, True):
            with self.assertRaises(ValueError):
                check.query_span(label)
        self.assertEqual(check.query_span(33), (16, 32))


class Generated(unittest.TestCase):
    def test_split_inside_last_block(self):
        for family in ("sparse", "hybrid"):
            with self.subTest(family=family):
                full = check.measure(family)
                self.assertTrue(all(full.values()))
                self.assertEqual(check.measure(family, split=True), full)

    def test_development_scores_first_route_and_matches_shift(self):
        import torch
        from evaluation.controls import _next

        for family in ("sparse", "hybrid"):
            with self.subTest(family=family), torch.no_grad():
                model, ids, keys = check._fixture(family)
                ids[:, -8:] = keys
                self.assertEqual(
                    (ids[0] != ids[1]).nonzero().flatten().tolist(), list(range(312, 319))
                )
                routes = []
                for row in ids.split(1):
                    state = model.commit(row)
                    _, first, route = _next(model, state, 42)
                    routes.append(route)
                    self.assertEqual(route["pages"], state.index.selected[0, 0].tolist())
                    hidden, _ = model.hidden_causal(torch.cat((row, row[:, :1]), 1))
                    torch.testing.assert_close(first, model.logits(hidden[:, -1]))
                self.assertEqual(routes[0], routes[1])
                self.assertEqual(len(routes[0]["pages"]), 2)
