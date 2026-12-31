"""A generated tiny F2, two query budgets and one free-running block commit."""

import json
import unittest

from guard_greedy.diagnostic import compare


def tiny():
    import torch
    from cycle_four import model

    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(42)
        net = model.make("F2", "tiny").eval()
        result = []
        for bf16 in (False, True):
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16, cache_enabled=False):
                for n in (1, 2):
                    result.append(dict(bf16=bf16, **compare(net, n)))
    return result


class Tiny(unittest.TestCase):
    def test_generated_model(self):
        for d in tiny():
            with self.subTest(bf16=d["bf16"], queries=d["queries"]):
                self.assertEqual((d["emissions"], d["lookups"], d["generated"]), (12, 12, 10))
                self.assertEqual(d["decode_queries"], 2 * d["queries"])
                self.assertTrue(d["admitted"] and d["pointer_steps"] and d["replay_equal"])
                self.assertEqual(d["greedy_mismatches"], 0)
                self.assertLess(d["max_dense_nats"], 1e-10)
                self.assertLess(d["max_normalization_error"], 1e-11)
                self.assertTrue(d["native_base_id_match"])
                self.assertLess(d["native_after_commit_nats"], 2e-5)


if __name__ == "__main__":
    print(json.dumps(tiny(), indent=2, sort_keys=True, allow_nan=False))
