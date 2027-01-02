"""Private capture smoke on a generated emitter. No checkpoint reads."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import numpy as np
import torch

import short_index
import suffix_packed
from dual_greedy import Emission
from adaptive_latency import CASES, public
from adaptive_latency.run import controls, request


class Generated:
    def __init__(self, net):
        self.position = 0
        self.vocab = 8192

    def prefill(self, prefix):
        self.position = sum(1 for _ in prefix)

    def emit(self):
        return Emission(np.zeros(self.vocab, dtype=np.float32), (), (), (), 0., -np.inf)

    def append(self, y):
        self.position += 1


class Fixture(TestCase):
    @mock.patch("adaptive_latency.run.F2", Generated)
    def test_paths(self):
        prompts = {case:public(case) for case in CASES}
        with TemporaryDirectory() as tmp, short_index.built(parent=tmp) as short:
            packed = suffix_packed.Library(suffix_packed.binding(Path(tmp)))
            with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
                oracle = controls(None,prompts,(short,packed))
                for case in CASES:
                    self.assertEqual(oracle[case]["A16"]["initial"], case)
                    self.assertEqual(oracle[case]["A4"]["initial"],"absent")
                    self.assertEqual(oracle[case]["A16"]["unpacked"],oracle[case]["A16"]["full"])
                self.assertEqual(len({oracle[case]["A4"]["full"] for case in CASES}),1)
        with self.assertRaises(ValueError):
            request(None, "N4", *prompts["short"])
