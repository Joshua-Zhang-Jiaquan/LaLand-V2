"""Generated F2 integration. Imports PyTorch only when explicitly run."""

from contextlib import nullcontext
from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from dual_greedy.f2 import F2
from frozen_reader import prepared
from joint_postings import built
from prepared_incremental.tests.test_prepared import generated
from sketch_neural.tests.model_fixture import _Tiny, _mode
from sketch_service import Adapter, PATHS, VOCAB
from sketch_service.oracle import audit, run
from sketch_stream.tests.test_stream import generated as inputs


class _Capture(_Tiny):
    # Only in this fixture. No extra channels in the network or before projection.
    def prefill(self, ids):
        return np.pad(super().prefill(ids), ((0, 0), (0, 608)))

    def emit(self):
        emission, h = super().emit()
        return emission, np.pad(h, ((0, 0), (0, 608)))


class _Narrow(Adapter):
    def __init__(self):
        super().__init__(96)
        self.full = Adapter().identity

    def project(self, emission):
        assert emission.logits.shape == (96,)
        row = super().project(emission)
        padded = np.pad(row.native.scores, (0, VOCAB-96), constant_values=np.finfo(np.float32).min)
        return replace(row, native=row.native._replace(rank=self.full, scores=padded))


class Integration(unittest.TestCase):
    def test_real_call_order_on_tiny(self):
        self.assertEqual(torch.get_num_threads(), 1)
        net = generated().requires_grad_(False)
        x, _, _, transform, weights, _ = inputs()
        x.setflags(write=False)

        def original():
            return nullcontext(F2(net))

        with (torch.inference_mode(), _mode(), prepared(net) as pool, built() as library,
              patch("sketch_service.Capture", _Capture), patch("sketch_service.oracle.Capture", _Capture)):
            result = run(5, x, original, pool.reader, library, _Narrow(), transform, weights)
        self.assertEqual({row["path"] for row in result["runs"]}, set(PATHS))
        check = audit(result, 5, x)
        self.assertLessEqual(check["decimal"], 1.e-10)
        self.assertLessEqual(max(check["loss"], check["law"]), 1.e-12)


if __name__ == "__main__":
    unittest.main()
