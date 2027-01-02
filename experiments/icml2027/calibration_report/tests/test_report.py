"""Aggregate-only checks including the chart, radio controls and unit boundaries."""
import csv
from html.parser import HTMLParser
from io import StringIO
import unittest
from xml.etree import ElementTree as xml

from calibration_report import DOMAINS,PINS,csv_text,estimates,evidence,level_list
from calibration_report.__main__ import page
from calibration_report.figure import figure


class Inspect(HTMLParser):
    def __init__(self):
        super().__init__()
        self.labels,self.picks,self.panels,self.chosen = [],[],[],[]
        self.active = set()

    def handle_starttag(self,tag,attrs):
        a = dict(attrs)
        if tag=="label":
            self.labels.append(a["for"])
        if tag=="input":
            self.picks.append(a["id"])
            if "checked" in a:
                self.chosen.append(a["id"])
        if a.get("class","").startswith("panel "):
            self.panels.append(a["class"].split()[-1])
        self.active.update(k for k in a if k in ("src","href","action") or k.startswith("on"))
        if tag in ("script","iframe","object"):
            self.active.add(tag)


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.z = evidence()

    def test_controls(self):
        g = page(self.z)
        a = Inspect()
        a.feed(g)
        self.assertFalse(a.active)
        self.assertEqual(a.chosen,["mean"])
        for keys in (a.labels,a.picks,a.panels):
            self.assertEqual(keys,list(DOMAINS))
        for k in DOMAINS:
            self.assertIn(f"#{k}:checked~.{k}",g)
            for _,v in level_list(self.z,k):
                self.assertTrue(0<v<5.2)
                self.assertIn(f">{v:.4f}</strong>",g)
        for pin in PINS.values():
            self.assertIn(pin,g)

    def test_scope_and_units(self):
        a,c,x,f,t,q = self.z
        self.assertEqual(c["views"]["intact"]["cost"]["supported"],27130)
        self.assertEqual(f["minimum_lag"],265969)
        for k in ("recent","exchange"):
            self.assertGreater(f["contrasts"][k]["mean"],0)
            self.assertLess(f["contrasts"][k]["trimmed"],0)
        self.assertLess(x["effects"]["crop C minus A"]["band95"][0],0)
        self.assertGreater(x["effects"]["swap C minus A"]["band95"][0],0)
        self.assertLess(x["effects"]["swap C minus A"]["unscaled95"][0],0)
        self.assertEqual(q["decision"]["positive"],["F1","F2","H1","H2"])
        self.assertEqual(q["decision"]["unresolved"],["Qwen"])

    def test_csv(self):
        rows = list(csv.DictReader(StringIO(csv_text(self.z))))
        self.assertEqual(len(rows),15)
        for r,(p,k,d,u,n) in zip(rows,estimates(self.z),strict=True):
            self.assertEqual((r["panel"],r["contrast_or_reader"]),(p,k))
            self.assertEqual(r["units"],"bits/byte" if p=="shared" else "nats/target")
            self.assertEqual(int(r["total_units"]),n)
            self.assertEqual(float(r["gain"]),d["mean"])
            self.assertEqual([float(r[k]) for k in ("joint_95_low","joint_95_high")],d["band95"])

    def test_chart(self):
        scene = xml.fromstring(figure(self.z))
        text = " ".join(scene.itertext())
        self.assertEqual(len(scene.findall("{*}circle")),5)
        for i,(_,_,z,_,n) in enumerate(estimates(self.z)):
            if i in (0,1,2,6,7):
                self.assertIn(f"{z['mean']:+.4f}",text)
                a,b = z["band95"]
                self.assertTrue((-.02<=a<=b<=.11) if n==120 else (-.17<=a<=b<=.35))
        for r in self.z[-1]["readers"].values():
            mean = r["levels"]["calibrated"]["mean"]
            self.assertTrue(0<mean<=1.25)
            self.assertIn(f"{mean:.6f}",text)
