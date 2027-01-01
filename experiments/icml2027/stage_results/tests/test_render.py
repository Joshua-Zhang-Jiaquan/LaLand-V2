"""Rebuild all views directly from the public receipts."""

import csv
import copy
import io
import re
import unittest
from html.parser import HTMLParser
from xml.etree import ElementTree

from stage_results import render, chart


class Structure(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = set()
        self.toggles = []
        self.checked = []
        self.labels = []
        self.text = []
        self.active = False

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag in {"script", "iframe", "object", "embed", "link", "img", "form"} or any(
            k.startswith("on") or k in ("src", "href") for k in a
        ):
            raise ValueError("active or external content")
        if "id" in a:
            if a["id"] in self.ids:
                raise ValueError("duplicate ID")
            self.ids.add(a["id"])
        if tag == "input":
            assert a["type"] == "radio" and a["name"] == "stage"
            self.toggles.append(a["id"])
            if "checked" in a:
                self.checked.append(a["id"])
        if tag == "label":
            self.labels.append(a["for"])
        if tag == "tbody":
            self.active = True

    def handle_endtag(self, tag):
        if tag == "tbody":
            self.active = False

    def handle_data(self, data):
        if self.active and data.strip():
            self.text.append(data)


class TestRender(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.items = render.endpoints()

    def test_csv_round_trip(self):
        raw = render.table(self.items)
        rows = list(csv.DictReader(io.StringIO(raw)))
        self.assertEqual(len(rows), len(self.items) * 4)
        for i, d in enumerate(self.items):
            for j, a in enumerate(render.READERS):
                row = rows[4 * i + j]
                self.assertEqual(len(row), 20)
                self.assertEqual(
                    [int(row[k]) for k in ("step", "positions", "width")],
                    [d[k] for k in ("step", "positions", "width")],
                )
                self.assertEqual(row["reader"], a)
                r = d["readers"][a]
                self.assertEqual(
                    [float(v) for v in list(row.values())[4:17]],
                    [
                        r["nll16"],
                        r["nll4"],
                        r["nllfull"],
                        *r["penalty"],
                        r["exact"],
                        r["removed"],
                        r["revised"],
                        r["stale"],
                        r["bpb"],
                        d["qwen_bpb"],
                        r["optimizer_hours"],
                    ],
                )
                effect = (d["cost"] or {}).get(a[0]) if a[1] == "2" else None
                self.assertEqual(
                    [float(v) if v else None for v in list(row.values())[-3:]],
                    effect or [None] * 3,
                )

    def test_every_html_cell_and_stage(self):
        structure = Structure()
        body = render.html(self.items)
        structure.feed(body)
        structure.close()
        ids = [f's{d["step"]}' for d in self.items]
        self.assertEqual(structure.toggles, ids)
        self.assertEqual(structure.labels, ids)
        self.assertEqual(structure.checked, ids[-1:])
        self.assertEqual(
            structure.ids, set(ids + [f'p{d["step"]}' for d in self.items])
        )
        cells = []
        for i, d in enumerate(self.items):
            self.assertIn(f'#{ids[i]}:checked ~ #p{d["step"]}{{display:block}}', body)
            for a, p in d["readers"].items():
                cells += [
                    a,
                    *(format(p[k], ".5f") for k in ("nll16", "nll4", "nllfull")),
                    *(str(p[k]) for k in ("exact", "removed", "revised", "stale")),
                    format(p["optimizer_hours"], ".2f"),
                ]
                self.assertIn(render.interval(p["penalty"]), body)
            for ci in (d["cost"] or {}).values():
                if ci is not None:
                    self.assertIn(render.clock(ci), body)
        self.assertEqual(structure.text, cells)
        for pct in re.findall(r"(?:left|width):(-?[\d.]+)%", body):
            self.assertTrue(0 <= float(pct) <= 100)

    def test_vector_graph(self):
        root = ElementTree.fromstring(chart.svg(self.items))
        ns = "{http://www.w3.org/2000/svg}"
        plotted = sum(
            1 for node in root.iter() if node.tag in {ns + "circle", ns + "path"}
        )
        extra = sum(
            v is not None for d in self.items for v in (d["cost"] or {}).values()
        )
        self.assertEqual(plotted, 4 + 12 * len(self.items) + extra)
        labels = [node.text for node in root.iter(ns + "text")]
        for label in chart.LABELS[: len(self.items)]:
            self.assertEqual(labels.count(label), 4)

    def test_unavailable_cost_is_never_zero(self):
        items = copy.deepcopy(self.items)
        items[-1]["cost"]["H"] = None
        self.assertIn("H2 has no matched estimate", render.html(items))
        self.assertTrue(render.table(items).splitlines()[-1].endswith(",,,"))
        ElementTree.fromstring(chart.svg(items))

    def test_fail_closed(self):
        items = copy.deepcopy(self.items)
        for bad in (items[:2], items[::-1], items + [items[-1]]):
            with self.assertRaises(ValueError):
                render.html(bad)
        for key, value in [
            ("nll16", float("nan")),
            ("nllfull", 5.9),
            ("exact", 41),
            ("removed", False),
            ("revised", 40),
            ("penalty", [-1.0, 0.0, 1.0]),
        ]:
            bad = copy.deepcopy(self.items[:3])
            bad[2]["readers"]["F2"][key] = value
            for f in (render.html, render.table, chart.svg):
                with self.subTest(f=f.__name__, key=key), self.assertRaises(ValueError):
                    f(bad)

    def test_missing_stage_never_interpolated(self):
        from unittest.mock import patch

        with patch.dict(render.load.PINS, {11778: {}}, clear=True):
            with self.assertRaises(ValueError):
                render.endpoints()
