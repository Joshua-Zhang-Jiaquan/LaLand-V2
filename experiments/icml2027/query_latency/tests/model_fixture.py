"""Optional full CPU integration on a generated tiny F2. No measured setup or corpus."""

from contextlib import nullcontext
import sys
import unittest

import numpy as np
import torch

from dual_greedy.f2 import F2
from first_latency import provenance
from first_read.score import as_single
from frozen_reader import prepared
from joint_postings import built
from prepared_incremental.tests.test_prepared import generated
from query_latency import header, schedule
from query_latency.meter import expected
from query_latency.request import audit, run_block
from query_latency.run import recheck


class Tiny(unittest.TestCase):
    def test_block(self):
        torch.set_num_threads(1)
        self.assertEqual(header()["checkpoint"], provenance()["checkpoint"])
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(42)
            net = generated().requires_grad_(False)
            independent = as_single(net)
        document = np.random.default_rng(42).integers(0, 90, 16384, dtype="<u4")
        document[16124:16153] = document[990:1019]
        document.flags.writeable = False
        identity = next(schedule())
        with (built() as library, torch.inference_mode(),
              torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False),
              prepared(net) as pool):
            block = run_block(identity, document, lambda: nullcontext(F2(net)),
                              pool.reader, library, None, single=independent)
            for key, item in block["controls"].items():
                for counts in item["calls"].values():
                    self.assertEqual(counts, expected(int(key)))
        self.assertEqual(tuple(run["path"] for run in block["runs"]), identity[3])
        self.assertIsNone(sys.getprofile())
        self.assertLessEqual(audit(block, identity, document), 1e-10)
        # The generated model carries no 200M setup receipt.
        with self.assertRaises(ValueError):
            recheck([block], [(identity, document)])
