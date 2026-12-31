"""Mutation checks for aggregate links, contrast directions and manuscript layout."""

from copy import deepcopy
import unittest
from unittest.mock import patch

import cycle_four_records as paper
from verify import inventory


class CycleFour(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = paper.load()

    def reject(self, *changes):
        data = deepcopy(self.data)
        for path, value in changes:
            obj = data
            for key in path[:-1]:
                obj = obj[key]
            obj[path[-1]] = value
        with self.assertRaises(ValueError):
            paper.render(data)

    def test_rebuild(self):
        paper.verify()
        text = paper.render(self.data)
        self.assertEqual(inventory(text), (1, 4))
        self.assertEqual(text.count(r"\subsection{"), 1)
        self.assertIn(r"+0.00167\;[-0.00003,+0.00342]", text)
        self.assertIn(r"-0.02989\;[-0.04603,-0.01612]", text)
        self.assertIn(r"+27.5\;[+10.0,+45.0]", text)
        self.assertIn("10,880", text)
        self.assertNotIn("github.com", text)

    def test_every_input_pinned(self):
        self.assertEqual(len(set(paper.SOURCES.values())), 8)
        for key in paper.SOURCES:
            with self.subTest(key=key), patch.dict(paper.SOURCES, {key: "0" * 64}):
                with self.assertRaises(ValueError):
                    paper.load()

    def test_reader_identity_and_exposure(self):
        self.reject(((paper.SIZE, "readers", "H1", "text_parameters"), 200000000))
        self.reject(((paper.ORDINARY, "readers", "H1", "corpus"), "other"))
        self.reject(((paper.ORDINARY, "reference"), "other"))
        self.reject(((paper.ORDINARY, "training_width"), 16384))
        self.reject(((paper.SAVES, "through", "H2"), 10880))
        self.reject(((paper.SAVES, "readers", "F2", -1, "receipt", "positions"), 6374024192))
        self.reject(
            (
                (paper.COST, "arms", "F2", "checkpoint"),
                self.data[paper.COST]["arms"]["F1"]["checkpoint"],
            )
        )

    def test_timing(self):
        self.reject(((paper.COST, "arms", "H1", "first"), 10368))
        self.reject(((paper.COST, "arms", "F1", "positions_per_second"), 75043.0))
        self.reject(((paper.COST, "cards_per_job"), 4))
        self.reject(((paper.COST, "credited_hours"), 356.86))
        self.reject(((paper.SAVES, "readers", "H1", 5, "seconds"), 0))

    def test_pairs_and_uncertainty(self):
        self.reject(((paper.ORDINARY, "draws"), 1000))
        self.reject(((paper.ORDINARY, "contrasts", "H2_vs_H1_context", "ci95"), [0.1, -0.1]))
        self.reject(((paper.SAVES, "pairs", "10880", "F2_vs_F1_context", "ci95"), [0, 0.002]))
        self.reject(((paper.SAVES, "readers", "F1", -1, "short"), 4.2))
        self.reject(((paper.PROFILE, "results", "constructed", "suffix"), 512))
        gain = (paper.PROFILE, "results", "constructed", "metrics", "nll", "F2_gain")
        self.reject((gain + ("ci95",), [float("-inf"), 0.0]))
        # Preserve the mean while replacing a domain contrast with a different domain's.
        by = (paper.ORDINARY, "contrasts", "H2_vs_H1", "by_domain")
        domain = self.data[paper.ORDINARY]["contrasts"]["H2_vs_H1"]["by_domain"]
        self.reject((by + ("math",), domain["qa"]), (by + ("qa",), domain["math"]))

    def test_revisions_and_packing(self):
        self.reject(((paper.PACKING, "domains", "english", "extends"), 20))
        self.reject(((paper.REVISION, "report"), "other"))
        self.reject(((paper.REPLAY, "binding", "checkpoints", "F2"), "other"))
        self.reject(((paper.REPLAY, "results", "matched_native"), False))
        self.reject(((paper.REPLAY, "results", "readers", "H2", "counts", "native", "latest"), 34))
        self.reject(((paper.PROFILE, "results", "injected", "arms", "F1", "english", "removed"), 1))
        delta = (paper.REVISION, "h2_minus_f2", "native")
        self.reject((delta + ("increased",), 3), (delta + ("decreased",), 14))


if __name__ == "__main__":
    unittest.main()
