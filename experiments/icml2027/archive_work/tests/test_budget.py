"""Independent arithmetic checks with no tensors or corpus inputs."""

import json
from unittest import TestCase

from archive_work import budget, render


class Accounting(TestCase):
    def test_16k_products(self):
        paths = budget()["requests"]["16384"]["methods"]
        # Address MACs, opportunity MACs and total retained bytes.
        want = {
            "RA": (2705326080, 2684354560, 21037056),
            "RL": (676331520, 671088640, 5308416),
            "D": (2705326080, 671088640, 21037056),
            "Time": (739737600, 671088640, 5815296),
            "TimeAll": (739737600, 734003200, 5815296),
            "Global": (676496640, 671088640, 5321984),
        }
        want.update(Cluster=want["Time"], ClusterAll=want["TimeAll"])
        self.assertEqual(paths.keys(), want.keys())
        for name, (a, o, kept) in want.items():
            v = paths[name]
            self.assertEqual((v["address"]["macs"], v["opportunity"]["macs"]), (a, o))
            self.assertEqual(v["similarity_macs"], a+o)
            self.assertEqual(v["macs_vs_ra"], (a+o)/5389680640)
            self.assertEqual(v["storage_bytes"]["retained"], kept)
            self.assertEqual(v["retained_vs_ra"], kept/21037056)

    def test_shared_and_incremental_storage(self):
        for r in budget()["requests"].values():
            old = r["older_positions"]
            self.assertEqual(r["earlier_id_bytes"], 4*old)
            for name, v in r["methods"].items():
                b = v["storage_bytes"]
                self.assertEqual(b["local_bf16"], 5*1024**2)
                self.assertEqual(b["ids"], 4*(old+4096))
                packed = name.startswith(("Time", "Cluster"))
                self.assertEqual(b["selectors"]*8, 2*old if packed else 0)
                self.assertEqual(b["surprise"], old if packed or name == "Global" else 0)
                self.assertEqual(b["archive"], b["older_bf16"]+b["selectors"]+b["surprise"])
                self.assertEqual(b["retained"], b["archive"]+b["ids"]+b["local_bf16"])
                self.assertEqual(v["archive_vs_ra"], b["archive"]/(1280*old))
            paths = r["methods"]
            self.assertEqual(paths["D"]["storage_bytes"], paths["RA"]["storage_bytes"])
            self.assertEqual(paths["Time"], paths["Cluster"])
            self.assertEqual(paths["TimeAll"], paths["ClusterAll"])

    def test_logical_scan_and_tiling(self):
        for r in budget()["requests"].values():
            n = r["positions"]
            for name, m in r["methods"].items():
                a, o = m["address_logits"], m["opportunity_logits"]
                first = 4096 if name == "RL" else n
                second = n if name in ("RA", "TimeAll", "ClusterAll") else 4096
                self.assertEqual(a["cells"], first*258)
                self.assertEqual(o["cells"], second*256)
                self.assertEqual(a["fp32_bytes"], first*258*4)
                self.assertEqual(o["block_fp32_bytes"], second*32*4)
                self.assertEqual(o["blocks"], 8)
                self.assertEqual(o["blocks"]*o["block_cells"], o["cells"])
                for scan in (a, o):
                    stop = scan["positions"]
                    self.assertEqual(scan["visible_target_pairs"], sum(range(stop-256, stop)))
                for key, queries in (("address", 258), ("opportunity", 256)):
                    matrix = m[key]
                    self.assertEqual(matrix["dots"], queries*matrix["keys"])
                    self.assertEqual(matrix["macs"], matrix["dots"]*640)
                    self.assertEqual(matrix["macs_vs_ra"], matrix["keys"]/n)

    def test_large_width_formulas(self):
        ledger = budget()
        for length, count, macs, kept in (("262144", 8064, 2678947840, 16935936),
                                          ("524288", 16256, 4031610880, 28797952)):
            paths = ledger["requests"][length]["methods"]
            self.assertEqual(paths["Time"]["centers"], count)
            self.assertEqual(paths["Time"]["similarity_macs"], macs)
            self.assertEqual(paths["Time"]["storage_bytes"]["retained"], kept)
            alt = ledger["fixed_384_alternative"][length]
            for name, v in alt.items():
                self.assertEqual(v["centers"], 384)
                self.assertEqual(v["similarity_macs"],
                                 ledger["requests"]["16384"]["methods"][name]["similarity_macs"])
                self.assertEqual(v["address_logits"], paths[name]["address_logits"])
                self.assertEqual(v["opportunity_logits"], paths[name]["opportunity_logits"])
                self.assertLess(v["storage_bytes"]["retained"], paths[name]["storage_bytes"]["retained"])

    def test_deterministic_json_and_markdown(self):
        first = budget()
        self.assertEqual(first, json.loads(json.dumps(first, allow_nan=False)))
        first["requests"].clear()
        self.assertEqual(len(budget()["requests"]), 3)
        text = render()
        self.assertEqual(text, render())
        for literal in ("5,389,680,640", "506,880", "1,410,826,240", "1,473,740,800",
                        "262,144", "524,288", "surprise", "scans all earlier positions"):
            self.assertIn(literal, text)
