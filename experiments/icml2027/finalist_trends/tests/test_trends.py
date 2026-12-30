"""Generated extensions exercise both signs, exact overlaps and all grid lengths."""

import csv
from copy import deepcopy
from hashlib import sha256
import io
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
from xml.etree import ElementTree as ET

from finalist_trends import records as data
from finalist_trends.render import draw, tabulate


def extend(last=896):
    doc = data.load()
    doc["last"] = last
    for arm, rows in doc["arms"].items():
        for step in range(896, last + 1, 128):
            # Fabricated equal endpoints force tied labels in each panel.
            row = deepcopy(rows[-1])
            row.update(step=step, positions=step * 524288,
                       retrieval=step == 2048, text_4k=5.125, text_16k=5.0,
                       domains_16k=dict.fromkeys(data.DOMAINS, 5.0))
            row["trainer_h100_hours"] += 0.5
            for field in data.DIGESTS:
                row[field] = sha256(f"{field}/{arm}/{step}".encode()).hexdigest()
            rows.append(row)
    return doc


def checked(doc, prior=None):
    raw = data.encoded(doc)
    return data.verify(raw, sha256(raw).hexdigest(), data.load() if prior is None else prior)


def elements(root, tag):
    return list(root.iter(f"{{http://www.w3.org/2000/svg}}{tag}"))


class Integrity(TestCase):
    def test_pins_required_even_for_valid_source(self):
        raw = data.encoded(extend())
        path = Path("generated.json")
        pin = sha256(raw).hexdigest()
        for args in ((path,), (None, pin), (path, "0" * 64)):
            with self.assertRaises(ValueError), patch.object(
                Path, "read_bytes", side_effect=[data.BASE.read_bytes(), raw]
            ):
                data.load(*args)
        with patch.object(Path, "read_bytes", side_effect=[data.BASE.read_bytes(), raw]):
            self.assertEqual(data.load(path, pin)["last"], 896)
        with self.assertRaises(ValueError):
            data.verify(raw,pin)
        with self.assertRaises(ValueError):
            data.verify(data.BASE.read_bytes(), "0" * 64)

    def test_prior_full_history_and_metadata(self):
        prior = extend()
        new = extend(1024)
        self.assertEqual(checked(new, prior), new)
        a,b = data.encoded(prior),data.encoded(new)
        chain = [("previous.json", sha256(a).hexdigest())]
        with patch.object(Path,"read_bytes", side_effect=[data.BASE.read_bytes(),a,b]):
            self.assertEqual(data.load("latest.json",sha256(b).hexdigest(),chain), new)
        for k,v in (("seed", 42.0), ("approval", "0" * 64), ("development_only",1),
                    ("documents",255), ("terminal_selection", True), ("extra",None)):
            with self.subTest(field=k), self.assertRaises(ValueError):
                checked({**new,k:v})
        for idx in (0,1,2,3):
            tampered = deepcopy(new)
            tampered["arms"][data.ARMS[1]][idx]["text_4k"] += 1e-9
            with self.assertRaises(ValueError):
                checked(tampered,prior)
        with self.assertRaises(ValueError):
            checked(new,new)

    def test_four_complete_ordered_arms(self):
        for change in ("drop","rename","skip","duplicate","shuffle","past","offgrid"):
            doc = extend(1024)
            arms = doc["arms"]
            rows = arms[data.ARMS[0]]
            if change=="drop":
                arms.pop(data.ARMS[-1])
            elif change=="rename":
                arms["s27-alt-s42"]=arms.pop(data.ARMS[0])
            elif change=="skip":
                rows.pop(1)
            elif change=="duplicate":
                rows[3]=rows[2]
            elif change=="shuffle":
                rows.reverse()
            else:
                doc["last"] = 2176 if change == "past" else 1025
            with self.subTest(change=change), self.assertRaises(ValueError):
                checked(doc)

    def test_mutated_new_metrics_and_types(self):
        for key,val in (("step",896.0),("positions",896*524288+1), ("retrieval",1),
                        ("text_16k",5.001),("text_4k",-0.1), ("checkpoint","x"*64),
                        ("trainer_h100_hours",0.1), ("sidecar",False), ("other",0),
                        ("domains_16k",{}), ("last_128_updates",None)):
            doc=extend()
            doc["arms"][data.ARMS[3]][-1][key]=val
            with self.subTest(field=key),self.assertRaises(ValueError):
                checked(doc)
        for key,val in (("throughput",0),("mean_gpu_busy",1.01),
                        ("board_gib",True),("objective",-1), ("extra",1)):
            doc = extend()
            doc["arms"][data.ARMS[2]][-1]["last_128_updates"][key]=val
            with self.subTest(field=key),self.assertRaises(ValueError):
                checked(doc)
        rows=doc["arms"][data.ARMS[2]]
        rows[-1]["last_128_updates"]=rows[-2]["last_128_updates"]
        rows[-1]["development"]=rows[-2]["development"]
        with self.assertRaises(ValueError):
            checked(doc)

    def test_reject_duplicate_json_keys_and_nonfinite_values(self):
        original = data.encoded(extend())
        for new in (b'"last": 896, "last": 896',b'"last": NaN',b'"last": 1e999'):
            raw=original.replace(b'"last": 896',new)
            with self.assertRaises(ValueError):
                data.verify(raw,sha256(raw).hexdigest(),data.load())


class Rendering(TestCase):
    def test_csv_exact_append_only_and_public_bytes(self):
        base = data.load()
        folder = Path(data.__file__).parent
        self.assertEqual(draw(base), (folder/"trends-768.svg").read_bytes())
        self.assertEqual(tabulate(base), (folder/"trends-768.csv").read_bytes())
        extended = checked(extend(2048))
        raw = tabulate(extended)
        self.assertTrue(raw.startswith(tabulate(base)))
        rows = list(csv.DictReader(io.StringIO(raw.decode())))
        self.assertEqual(len(rows),52)
        for i, r in enumerate(rows):
            source = extended["arms"][data.ARMS[i%4]][i//4]
            self.assertEqual(int(r["positions"]),source["positions"])
            for key in ("4k","16k"):
                self.assertEqual(float(r["nll_"+key]),source["text_"+key])
            self.assertEqual(float(r["gap_16k_minus_4k"]),source["text_16k"]-source["text_4k"])

    def test_every_length_both_signs_ties_and_label_clearance(self):
        for last in range(768,2049,128):
            doc = checked(extend(last)) if last>768 else data.load()
            root = ET.fromstring(draw(doc))
            labels=elements(root,"text")
            count=(last-512)//128+1
            self.assertEqual(len(elements(root,"title")),1 + 8 * count)
            strings={x.text for x in labels}
            self.assertTrue({str(s) for s in range(512,last+1,128)} <= strings)
            self.assertTrue({"0","+0.010"} <= strings if last==768 else {"0","−0.12500"}<=strings)
            if last==768:
                self.assertTrue({"−0.00849","−0.00358","−0.00158","6.84353","6.84511"}<=strings)
            for key in ("nll_16k","gap_16k_minus_4k"):
                panel=next(g for g in elements(root,"g") if g.get("id")==key)
                ys=sorted(float(x.get("y")) for x in elements(panel,"text") if x.text in
                           {"S27","S28","S30","S37"})
                self.assertEqual(len(ys),4)
                self.assertGreaterEqual(min(b-a for a,b in zip(ys,ys[1:])),30.99)
                lines=[p for p in elements(panel,"polyline") if p.get("stroke")!="white"]
                self.assertEqual(len(lines),4)
                for line in lines:
                    xs=[float(p.split(",")[0]) for p in line.get("points").split()]
                    self.assertEqual(len(xs),count)
                    for i,x in enumerate(xs):
                        self.assertAlmostEqual(x,108+i*700/(count-1),delta=.006)
            for y,clearance in ((515,110),(872,110),(898,55)):
                xs=sorted(float(t.get("x")) for t in labels
                          if t.get("text-anchor")=="middle" and float(t.get("y"))==y)
                self.assertGreaterEqual(min(b-a for a,b in zip(xs,xs[1:])),clearance)
