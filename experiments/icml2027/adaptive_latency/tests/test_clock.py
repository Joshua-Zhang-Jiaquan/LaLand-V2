from copy import deepcopy
from unittest import TestCase

from adaptive_latency import (CASES, PATHS, blocks, digest, identity, phases, public,
                              quantiles, summarize, verify, verify_prompts)
from adaptive_latency.table import render


def aggregate():
    controls = {}
    observations = []
    for case in CASES:
        c = {}
        for path in PATHS:
            native = digest((case, "N16")) if path == "N16" else digest("N4")
            if path.startswith("A"):
                value = digest((case, path)) if path == "A16" else digest(path)
                c[path] = dict(native=native, full=value, unpacked=value,
                               initial=case if path == "A16" else "absent")
            else:
                c[path] = dict(native=native, full=native, unpacked=None, initial=None)
        controls[case] = c
    for i,case,order in blocks():
        rows = []
        for p in order:
            coef = 2 if p == "N16" else 1
            rows.append(dict(path=p, signature=controls[case][p]["full"],
                             cpu=[coef*(i+1), coef*2, coef*3], wall=[6,7,8]))
        observations.append({"case":case,"pass":i,"runs":rows})
    return dict(identity=identity(), controls=controls, blocks=observations,
                runtime=dict(numpy="1.2",torch="1.3",compiler="1"*64,
                             short_library="2"*64,exact_library="3"*64),
                report=summarize(observations))


class TestClock(TestCase):
    def test_generated_inputs(self):
        verify_prompts()
        self.assertEqual(public("short")[0][45:48],public("short")[0][-3:])
        self.assertEqual(len({(x[-3840:],y) for x,y in map(public,CASES)}),1)
        with self.assertRaises(ValueError):
            public("trained")

    def test_balance(self):
        for case in CASES:
            orders = [order for _,c,order in blocks() if case == c]
            for pos in zip(*orders, strict=True):
                self.assertCountEqual(pos, PATHS)

    def test_bootstrap_strata(self):
        self.assertEqual(quantiles([2.,4.,1.]*4),[2.,2.])
        self.assertEqual(quantiles([2.,1.,2.]*4),[2.,2.])
        self.assertEqual(phases([2,3,4]),dict(prefill=2,first=3,later=4,ttft=5,total=9))

    def test_ratio(self):
        record = aggregate()
        table = render(record)
        self.assertIn("2.000×",table)
        self.assertIn("supports a CPU saving",table)
        for b in record["blocks"]:
            for r in b["runs"]:
                r["cpu"] = r["wall"]
        record["report"] = summarize(record["blocks"])
        self.assertIn("unresolved",render(record))

    def test_reject(self):
        original = aggregate()
        for mutate in (lambda r:r["blocks"].pop(),
                       lambda r:r["blocks"][1]["runs"].reverse(),
                       lambda r:r["blocks"][2]["runs"][0].update(cpu=[1, True, 2]),
                       lambda r:r["controls"]["absent"]["A16"].update(initial="repeat"),
                       lambda r:r["controls"]["short"]["A16"].update(unpacked="1"*64),
                       lambda r:r["controls"]["short"]["A16"].update(native="2"*64),
                       lambda r:r["identity"].update(threads=2),
                       lambda r:r["runtime"].update(extra=True),
                       lambda r:r["report"]["cpu"]["ratios"]["N16/A16"]["total"].update(met=False)):
            record = deepcopy(original)
            mutate(record)
            with self.assertRaises(ValueError):
                verify(record)
