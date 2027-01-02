"""Synthetic phase counters. No reader or numerical runtime imports."""

import json
from unittest import TestCase

from sketch_stream_report import render


def generated():
    calls = dict.fromkeys(("init", "trace_setup", "global_prefill", "local_prefill",
                           "release", "return"), 1)
    calls["prompt_projection"] = 15
    serial = ("native_row query_projection global_retrieval global_lexical local_retrieval "
              "local_lexical first_prediction feedback second_retrieval second_prediction "
              "composition observe commit trace_commit record").split()
    calls.update(dict.fromkeys(serial, 256))
    clocks = {}
    for name, tick in (("process", 1000), ("thread", 800), ("wall", 2000)):
        phases = {k: dict(calls=16*n, zero=0, ns=16*n*tick) for k, n in calls.items()}
        samples = [sum(calls.values())*tick for _ in range(16)]
        # Nonuniform times and a half-nanosecond median.
        for j in range(16):
            samples[j] += j
            phases["record"]["ns"] += j
        samples[-1] += 16
        phases["record"]["ns"] += 16
        if name == "wall":
            phases["return"].update(zero=16, ns=0)
            samples = [n-tick for n in samples]
        clocks[name] = dict(requests_ns=samples[::-1], phases=phases)
    work = dict(targets=16384, projections=262144, index_bytes=7333976, resolver_bytes=992280,
                changed_codes=400, global_slots=12345, local_slots=45678, entries=260000,
                max_width=100, clipped_entries=14, clipped_rows=3, adjusted_rows=1)
    return dict(documents=64, timed=16, work=work, max_abs_law=1e-12, max_abs_nll=0., clocks=clocks)


class Report(TestCase):
    def test_complete_report(self):
        s = generated()
        before = json.dumps(s, sort_keys=True)
        out = render(s)
        self.assertEqual(before, json.dumps(s, sort_keys=True))
        self.assertEqual(out, render(json.loads(before)))
        for text in ("| Process CPU | 61.776136 | 3.8610085 | 3.8610075 | 0 |",
                     "| Process CPU | 0.304000 | 61.440136 | 0.032000 |",
                     "| Thread CPU | 0.243200 | 49.152136 | 0.025600 |",
                     "| Wall | 0.608000 | 122.880136 | 0.032000 |",
                     "| `prompt_projection` | 240 | 0.240000 | 0 |",
                     "| `return` | 16 | 0.016000 | 0 | 0.012800 | 0 | 0.000000 | 16 |",
                     "7,333,976", "992,280", "1,024 × U", "30,720", "2,314,544",
                     "260,000", "1e-12", "top-16 selection", "unresolved"):
            self.assertIn(text, out)
        self.assertEqual(out.count("| `"), 22)
        self.assertNotIn("requests_ns", out)
        self.assertNotIn("3861031", out)

    def test_missing_or_extra(self):
        for key in ("targets", "local_slots", "resolver_bytes"):
            s = generated()
            del s["work"][key]
            with self.assertRaises(ValueError):
                render(s)
        for path in ("clocks.thread", "clocks.wall.phases.return", "clocks.process.phases.commit.ns"):
            s = generated()
            obj = s
            *keys, last = path.split(".")
            for k in keys:
                obj = obj[k]
            del obj[last]
            with self.assertRaises(ValueError):
                render(s)
        s = generated()
        s["ids"] = []
        with self.assertRaises(ValueError):
            render(s)

    def test_invalid_values(self):
        for path, replacement in (
            ("documents", 64.), ("timed", 15), ("max_abs_law", True),
            ("max_abs_law", float("nan")), ("max_abs_nll", -1e-15),
            ("max_abs_nll", float("inf")), ("max_abs_law", 1.001e-12),
            ("work.entries", 16384*15), ("work.entries", 16384*16+50000),
            ("work.max_width", 144), ("work.max_width", 15),
            ("work.targets", 256), ("work.projections", 16384),
            ("work.changed_codes", 16385), ("work.local_slots", 0),
            ("work.global_slots", 32*16384+1), ("work.local_slots", 96*16384+1),
            ("work.index_bytes", 7333977), ("work.resolver_bytes", 0),
            ("work.adjusted_rows", False), ("work.clipped_entries", 301),
            ("work.clipped_rows", 0), ("work.clipped_rows", 15),
            ("clocks.wall.phases.return.zero", 15), ("clocks.thread.phases.release.zero", 17),
            ("clocks.thread.phases.record.ns", -1), ("clocks.thread.phases.commit.ns", 1.),
            ("clocks.process.requests_ns", [1]*16), ("clocks.thread.requests_ns", [1]*15),
            ("clocks.wall.requests_ns", [True]*16),
        ):
            s = generated()
            obj = s
            *keys, last = path.split(".")
            for k in keys:
                obj = obj[k]
            obj[last] = replacement
            with self.subTest(path=path), self.assertRaises(ValueError):
                render(s)

    def test_all_mark_multiplicities_and_times(self):
        for key, clock in generated()["clocks"].items():
            for phase in clock["phases"]:
                for field in ("calls", "ns"):
                    s = generated()
                    s["clocks"][key]["phases"][phase][field] += 1
                    with self.subTest(clock=key, phase=phase, field=field):
                        with self.assertRaises(ValueError):
                            render(s)

    def test_unrealizable_short_request(self):
        s = generated()
        ns = s["clocks"]["process"]["requests_ns"]
        ns[1] += ns[0]-1
        ns[0] = 1
        with self.assertRaisesRegex(ValueError, "shorter"):
            render(s)

    def test_zero_evidence_and_all_unresolved_phase(self):
        s = generated()
        s["work"].update(global_slots=0, local_slots=0, changed_codes=0, entries=15*16384,
                         max_width=15, clipped_entries=0, clipped_rows=0)
        s["max_abs_nll"] = 0
        self.assertIn("245,760", render(s))
