"""Generated F2 used only for checking the complete serial and durable paths."""
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from calibrated_latency import header,schedule,wire
from calibrated_latency.request import audit,run_block
from calibrated_latency.run import append,prefix,recheck
from distant_sums import custody
from dual_greedy.f2 import F2
from first_latency import provenance
from frozen_reader import prepared
from joint_postings import built
from ordinary_terms import archive
from prepared_incremental.tests.test_prepared import generated


class ModelRun(unittest.TestCase):
    def test_first_generated_request_group(self):
        self.assertEqual(header()["checkpoint"],provenance()["checkpoint"])
        torch.set_num_threads(1)
        net = generated().requires_grad_(False)
        document = np.random.default_rng(42).integers(0,90,16384,dtype="<u4")
        document[16124:16153] = document[990:1019]
        document.flags.writeable = False
        identity = next(schedule())
        def source():
            return nullcontext(F2(net))

        with built() as library, torch.inference_mode(), \
                torch.autocast("cpu",dtype=torch.bfloat16,cache_enabled=False), \
                prepared(net) as pool:
            block = run_block(identity,document,source,pool.reader,library,None)
            self.assertEqual([item["path"] for item in block["runs"]],["N4","N16","C16","C4"])

        with TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve()/"generated"
            meta = dict(fixture=True)
            with archive.lease(folder,None,writing=True):
                c = sha256()
                append(folder,c,0,meta,custody.emit)
                append(folder,c,1,block,custody.emit)
            with archive.lease(folder,c.hexdigest(),writing=False):
                rows,chain = prefix(folder,meta,c.hexdigest(),complete=False)
                self.assertEqual(chain.digest(),c.digest())
                self.assertEqual(wire(rows),wire([block]))
                self.assertLessEqual(audit(rows[0],identity,document),1e-10)
                # A tiny fixture carries no valid measured preparation.
                with self.assertRaises(ValueError):
                    recheck(rows,[(identity,document)])
                with self.assertRaises(ValueError):
                    prefix(folder,meta,c.hexdigest(),complete=True)
                with self.assertRaises(ValueError):
                    prefix(folder,meta,"a"*64,complete=False)
