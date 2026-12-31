"""Check public evidence, the priority arithmetic, separate units and graphic labels."""

import csv
from io import StringIO
from unittest import TestCase
from xml.etree import ElementTree as ET

from source_figure import records, render


class Figure(TestCase):
    def test_digest_and_linkage(self):
        for path, digest in records.PINS.items():
            with self.subTest(path=path), self.assertRaises(ValueError):
                records.pinned((records.ROOT / path).read_bytes()+b" ", digest)
        for i, key, value in (
            (0, "inputs.prior", "0"*64),
            (1, "source", "0"*64),
            (2, "inputs.prior.placement.json", "0"*64),
            (2, "groups", 541),
            (2, "sizes.within_limits", 0),
            (0, "total.parent.windows.262144.complete", 108),
            (0, "by_width.524288.taken.targets_past_262144", 68058),
            (3, "scheduled_including_prefix.524288.single_member_plain_rows", 1),
            (3, "scheduled_including_prefix.524288.by_minimum_prior_tokens.262144.rows_with_continuation", 1),
        ):
            data = records.inputs()
            obj = data[i]
            *path, field = key.split(".", 2) if key.endswith(".json") else key.split(".")
            for element in path:
                obj = obj[element]
            obj[field] = value
            with self.subTest(field=key), self.assertRaises(ValueError):
                records.records(*data)

    def test_no_reusing_wider_assignments(self):
        for view in ("parent", "tail", "other"):
            data = records.inputs()
            if view == "other":
                cell = data[2]["by_domain"]["math"]["windows"]["131072"]
                cell["widest_first_ceiling"] = cell["other_ceiling"]
                cell["minimum_shortfall"] = cell["slots"] - cell["other_ceiling"]
            else:
                cell = data[1]["placement"][view]["domains"]["math"]["262144"]
                cell["distinct_rows"] = cell["eligible"]
                cell["already_reserved"] = 0
                cell["positions"] = 262144 * cell["eligible"]
            with self.subTest(view=view), self.assertRaises(ValueError):
                records.records(*data)

    def test_csv_units_and_threshold(self):
        rows = records.records(*records.inputs())
        raw = render.tabulate(rows)
        self.assertEqual(raw, (render.HERE / "source-lengths.csv").read_bytes())
        data = list(csv.DictReader(StringIO(raw.decode())))
        self.assertEqual([r["width_tokens"] for r in data], list(records.WIDTHS))
        def counts(key):
            return [int(r[key]) for r in data]
        self.assertEqual(counts("intact_rows"), [0,0,1,58])
        self.assertEqual(counts("all_stages_packed_windows"), [0,2,94,777])
        self.assertEqual(counts("selected_windows"), [4,114,1682,7709])
        self.assertEqual(counts("selected_records"), [4,108,1558,5467])
        self.assertEqual(counts("a_selected_fills"), [4,104,1450,3909])
        self.assertEqual(counts("suffix_only_fills"), [3,56,1068,2369])
        self.assertEqual(counts("other_records_ceiling"), [0,70,1014,3378])
        self.assertEqual(counts("b_other_fills_ceiling"), [0,70,944,2364])
        self.assertEqual(counts("targets_gt_262144"), [68056,0,0,0])
        self.assertEqual(counts("targets_ge_262144"), [68058,0,0,0])
        self.assertEqual(counts("disjoint_256_spans_gt_262144"), [264,0,0,0])
        for row in rows:
            self.assertEqual(row["ordinary_targets"],row["ordinary_rows"]*row["width_tokens"])
            self.assertEqual(row["groups_size_qualified"],
                             row["other_records_ceiling"] + row["selected_records"])

    def test_matrix(self):
        rows = records.records(*records.inputs())
        raw = render.draw(rows)
        self.assertEqual(raw, (render.HERE / "source-lengths.svg").read_bytes())
        svg = ET.fromstring(raw)
        self.assertEqual(svg.get("aria-labelledby"), "title desc")
        self.assertEqual(svg.get("viewBox"), "0 0 1280 762")
        for row, group in zip(rows,svg.findall("{*}g"),strict=True):
            self.assertEqual(group.get("id"), f"width-{row['width_tokens']}")
            cells = group.findall("{*}text")
            self.assertEqual([c.text for c in cells],
                             [f"{row[k]:,}" for _,_,k,_ in render.COLUMNS])
            xs = [float(c.get("x")) for c in cells]
            self.assertGreaterEqual(min(b-a for a,b in zip(xs,xs[1:])),120)
        labels = " ".join(t.text for t in svg.findall("{*}text"))
        for s in ("0 of 1,536", "68,056 of 805,306,368", "0.00845%", "2 records in 2 rows",
                  "0.26%", "Do not add A and B"):
            self.assertIn(s, labels)
