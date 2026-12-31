import copy
import unittest

import torch

from anchored_postings import reader, retest, survey
from cycle_four import model
from one_index.tests.test_reader import tokens
from relay_transfer import run
from relay_transfer.tests.test_score import fixtures


class TestRescore(unittest.TestCase):
    def test_neural_route_and_test_consistency(self):
        x = tokens()[:, :192].clone()
        # Place a four-token intermediate early in A, away from the old probes.
        x[0, 32:48] = torch.arange(1, 17)
        x[0, -8:] = torch.tensor([66, 59, 56, 51, 1, 2, 3, 4])
        x[0, 96:100] = torch.arange(5, 9)
        x[0, 100:104] = torch.arange(44, 48)
        a, b = survey.select(x.flatten().numpy().astype("int32"))
        self.assertEqual(b[0], [2, 6])
        for role in ("F1", "F2"):
            torch.manual_seed(42)
            m = model.make(role, "tiny").eval()
            out = run.respond(m, reader.view(m), x)
            retest.validate(out, b)
            with self.assertRaises(ValueError):
                retest.validate(dict(out, address=[1, 6]), b)

    def test_pairing(self):
        rows = fixtures()
        z = copy.deepcopy(rows)
        same = retest.paired(rows, z)
        for v in same.values():
            self.assertEqual(v["ci95"], [0, 0])
            self.assertEqual(v["increased"], 0)
        for r in z:
            r["predictions"]["intermediate"] = r["predictions"]["actual"]
        different = retest.paired(rows, z)
        self.assertEqual(different["actual"]["delta"], 0)
        self.assertEqual(different["intermediate"]["decreased"], 16)
        self.assertEqual(different["intermediate"]["increased"], 0)
