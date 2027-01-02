"""Timing records here are deterministic synthetic counters, with no model input."""

from collections import Counter
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import sketch_clock as clock
from sketch_speed import aggregate, order
from sketch_speed.__main__ import checked, main
from sketch_speed._proof import ARMS, CLOCKS, MODES, canonical, digest, sources


def synthetic():
    pin = sources()
    primary = dict(sha256=digest("synthetic"), inputs=[])
    docs = []
    for i in range(16):
        x = dict(row=digest(["row", i]), suffix=digest(["suffix", i]),
                 states=digest(["states", i]), trace=digest(["trace", i]),
                 fit=digest("fit"), state_bytes=20971520, dictionary_bytes=1024*(90+i))
        primary["inputs"].append(x)
        series = []
        for arm, m in order(i):
            calls = dict.fromkeys(clock.PHASES, 256)
            calls.update(init=1, trace_setup=1, prompt_projection=63, prefill=63, release=1)
            if m == "S":
                calls.update(feedback=0, second_retrieval=0, second_features=0, second_prediction=0)
            factor = (10, 8, 7, 5)[ARMS.index(arm)]
            clocks = {c: {k: n*factor*(1+i)*(j+1) for k, n in calls.items()}
                      for j, c in enumerate(CLOCKS)}
            zero = {c: dict.fromkeys(calls, 0) for c in CLOCKS}
            memory = dict(index_bytes=7424072, index_array_bytes=7424048, fixed_bytes=2314544,
                          resolver_bytes=992280, dictionary_bytes=x["dictionary_bytes"],
                          retained_arrays=343296 if m == "S" else 814336)
            audit = dict(mode=m, passes=1 if m == "S" else 2, targets=256,
                         max_abs_law=0., max_abs_nll=0.)
            series.append(dict(arm=arm, mode=m, memory=memory, calls=calls, clocks=clocks,
                               zero_ticks=zero, audit=audit, codes=digest(["codes", i]),
                               first_pass=digest(["first", i]), outcome=digest([m, i])))
        projection = dict(sha256=digest(["projection", i]), eligible_prompt_rows=15000)
        rec = dict(document=i, source=pin, inputs=x, projection=projection, series=series)
        docs.append(dict(rec, sha256=digest(rec)))
    return docs, primary


def reseal(r):
    r["sha256"] = digest({k: v for k, v in r.items() if k != "sha256"})


class Reduction(TestCase):
    def test_latin_rotation(self):
        grid = [order(i) for i in range(16)]
        for a in ARMS:
            for m in MODES:
                pos = [row.index((a, m)) for row in grid]
                self.assertEqual(Counter(pos), dict.fromkeys(range(8), 2))
                for d in range(4):
                    by_domain = pos[d::4]
                    self.assertEqual(sorted(k//2 for k in by_domain), list(range(4)))
                    self.assertEqual(sum(k % 2 for k in by_domain), 2)
            for row in grid:
                self.assertEqual(abs(row.index((a, "S")) - row.index((a, "R"))), 1)
        for row in grid:
            self.assertEqual(sum(m == "S" for _, m in row[::2]), 2)
        for i in (True, -1, 16, 1.25):
            with self.assertRaises(ValueError):
                order(i)

    def test_ratios_inventory_and_determinism(self):
        docs, primary = synthetic()
        result = aggregate(docs, primary)
        self.assertEqual(canonical(result), canonical(aggregate(docs, primary)))
        self.assertEqual(result["requests"], 128)
        self.assertEqual(result["targets_per_cell"], 4096)
        self.assertEqual(result["memory_bytes"]["dictionary_range"], [90*1024, 105*1024])
        self.assertEqual(result["memory_bytes"]["packed_max_arrays"], {"S": 18668, "R": 26220})
        self.assertEqual(result["discordant"], [])
        self.assertEqual(result["eligible_prompt_rows"], 240000)
        self.assertNotIn(primary["inputs"][0]["row"], canonical(result).decode())
        for m in MODES:
            data = result["policies"][m]
            for c in CLOCKS:
                self.assertEqual(data["interaction_ms_per_request"][c], 0.)
                item = data["changes"]["original_to_both"]["clocks"][c]
                self.assertEqual(item["speedup"], 2.)
                self.assertEqual(item["wins"], 16)
                self.assertEqual(set(item["domain_speedup"].values()), {2.})
                self.assertEqual(data["changes"]["features_to_both"]["clocks"][c]["speedup"], 1.4)

    def test_disagreement_and_zero_tick(self):
        docs, primary = synthetic()
        row = next(r for r in docs[0]["series"] if r["arm"] == "both" and r["mode"] == "S")
        row["clocks"]["wall"]["prefill"] += 10**12
        row["clocks"]["cpu"]["init"] = 0
        row["zero_ticks"]["cpu"]["init"] = 1
        reseal(docs[0])
        summary = aggregate(docs, primary)
        self.assertIn(("S", "original_to_both"), summary["discordant"])
        self.assertEqual(summary["zero_ticks"]["cpu"], 1)

    def test_missing_duplicate_reordered_and_modified(self):
        docs, primary = synthetic()
        for changed in (docs[1:], docs[::-1], docs[:-1]+[docs[0]]):
            with self.assertRaises(ValueError):
                aggregate(changed, primary)
        docs[0]["series"][0]["clocks"]["cpu"]["commit"] += 1
        with self.assertRaisesRegex(ValueError, "damaged"):
            aggregate(docs, primary)
        for mutate in (
            lambda r: r["series"].pop(),
            lambda r: r["series"].reverse(),
            lambda r: r.update(source=digest("other")),
            lambda r: r["series"][0].update(first_pass=digest("other")),
            lambda r: r["series"][0].update(outcome=digest("other")),
            lambda r: r["series"][0].update(codes=digest("other")),
            lambda r: r["series"][0]["calls"].update(commit=255),
            lambda r: r["series"][0]["memory"].update(retained_arrays=1),
            lambda r: r["series"][0]["audit"].update(max_abs_law=1.e-9),
            lambda r: r["projection"].update(eligible_prompt_rows=16129),
            lambda r: r["inputs"].update(fit=digest("other")),
            lambda r: r["inputs"].update(suffix=digest(["suffix", 1])),
        ):
            docs, primary = synthetic()
            mutate(docs[0])
            reseal(docs[0])
            with self.assertRaises(ValueError):
                aggregate(docs, primary)

    def test_authenticated_command(self):
        docs, primary = synthetic()
        with TemporaryDirectory() as tmp:
            argv = ["sketch_speed"]
            for name, data in (("primary", primary), ("receipts", docs)):
                path = Path(tmp) / name
                payload = json.dumps(data).encode()
                path.write_bytes(payload)
                argv.extend((str(path), sha256(payload).hexdigest()))
            out = StringIO()
            with patch.object(sys, "argv", argv), redirect_stdout(out):
                main()
            self.assertEqual(out.getvalue().encode(), canonical(aggregate(docs, primary))+b"\n")
            with self.assertRaises(ValueError):
                checked(argv[1], "0"*64)
            path.write_bytes(b'{"a": 1, "a": 2}')
            with self.assertRaises(ValueError):
                checked(path, sha256(path.read_bytes()).hexdigest())
