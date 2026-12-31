import csv
from xml.etree import ElementTree
from unittest import TestCase

from shared_overlay.figure import table, svg, audit
from shared_overlay.paired import summarize
from shared_overlay.tests.test_paired import example


def sample():
    scores = summarize(*example())
    return dict(
        binding=dict(step=9728, split="development"),
        audit=dict(
            targets=4096,
            documents=16,
            trajectories=48,
            independent_positive_lower=scores["evidence_of_narrowing"],
        ),
        results=scores,
    )


class Render(TestCase):
    def test_signed(self):
        src = sample()
        text = svg(src)
        root = ElementTree.fromstring(text)
        self.assertEqual(len(list(root.iter("{http://www.w3.org/2000/svg}circle"))), 9)
        self.assertNotIn("private-test-marker", text)
        self.assertNotIn("<script", text)
        self.assertIn(f"{src['results']['narrowing']['posterior']['mean']:+.5f}", text)
        items = list(csv.DictReader(table(src).splitlines()))
        self.assertEqual(len(items), 36)
        self.assertEqual(
            len(set((r["family"], r["reader"], r["contrast"]) for r in items)), 36
        )

    def test_disagreement(self):
        for mutate in (
            lambda r: r["binding"].update(step=9727),
            lambda r: r["audit"].update(independent_positive_lower=False),
            lambda r: r["results"]["gaps"]["base"].update(mean=3),
            lambda r: r["results"]["scores"]["F2"]["fixed"]["by_domain"].update(math=4),
            lambda r: r["results"].update(draws=9999),
        ):
            x = sample()
            mutate(x)
            with self.assertRaises(ValueError):
                audit(x)
