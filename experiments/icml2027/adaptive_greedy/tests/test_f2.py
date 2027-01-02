"""Optional generated tiny F2 test. This file alone needs PyTorch."""

import unittest

import numpy as np

from adaptive_greedy import Session
from dual_greedy import Session as Native


class Adapter(unittest.TestCase):
    def test_neural_crop_and_clean_commit(self):
        import torch
        from cycle_four import model
        from dual_greedy.f2 import F2

        self.assertEqual(torch.get_num_threads(), 1)
        prompt = [11]*32 + list(range(8))*8
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.default_generator.manual_seed(29)
            net = model.make("F2", "tiny").eval()
            for bf16 in (False, True):
                with self.subTest(bf16=bf16), torch.autocast(
                    "cpu", dtype=torch.bfloat16, enabled=bf16, cache_enabled=False
                ):
                    reader = F2(net)
                    with Session(reader, prompt, neural_start=32, posterior_start=32) as s:
                        steps = list(s.teacher_forced(list(range(8))*3))
                        steps.extend(s.generate(8))
                        self.assertEqual(reader.position, 96)
                        self.assertIsNone(reader.read)
                        self.assertEqual(s.position, 128)
                        next_ids = s.predict()
                    # The same accepted suffix must rebuild the same 32 clean slots.
                    replay = Native(F2(net), prompt[32:], rule="base")
                    old = list(replay.teacher_forced(x.id for x in steps))
                    self.assertEqual([x.greedy.native for x in steps], [x.greedy for x in old])
                    np.testing.assert_allclose(
                        [(x.nll.native, x.nll.posterior) for x in steps],
                        [(x.nll.base, x.nll.posterior) for x in old], atol=1e-12, rtol=0,
                    )
                    self.assertEqual(next_ids.native, next(replay.generate(1)).id)
                    direct = net.commit(torch.tensor([prompt[32:]]), seeds=42)
                    direct = net.commit(torch.tensor([[s.id for s in steps]]), direct, seeds=42)
                    self.assertTrue(torch.equal(
                        net.predict(reader.state, generate=False)[0],
                        net.predict(direct, generate=False)[0],
                    ))
