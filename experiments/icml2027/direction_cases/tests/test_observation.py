"""Exercise all conditions on generated inputs with the historical reader."""

from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from cycle_four.model import make
from direction_cases import observation as obs, expected
from source_262.observation import measure as previous


class ShortMirror(TestCase):
    def test_full_test_on_generated_inputs(self):
        width = 12288
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(911)
            net = make("F2", "tiny").eval()
            intact = torch.randint(0, 38, (1, width))
            other = intact.clone()
            other[:, :3840] = torch.randint(0, 38, (1, 3840))
            # Reserve a target ID that is absent from both exchanged spans.
            intact[:, -1] = other[:, -1] = net.cfg.text_vocab - 1
        ids = intact[:, 4096:], intact, other
        source = tuple(x.numpy().astype("<u4").tobytes() for x in ids)

        def budget(audit):
            result = expected(audit)
            result["committed"] = result["reconstructed"] = (6 if audit else 3) * (
                width - 256
            )
            return result

        with (
            torch.inference_mode(),
            torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False),
        ):
            measured = [previous(net, x) for x in ids]
            routes = [item[1] for item in measured]
            old = np.stack([item[0] for item in measured])
            with patch.multiple(
                obs,
                FULL=width,
                PREFIX=width - 256,
                TEXT=net.cfg.text_vocab,
                expected=budget,
            ):
                results, subset, matched = obs.measure(net, source, routes, old, True)
                simple, active, counts = obs.measure(net, source, routes, old, False)
                self.assertEqual(results.shape, (256, 2, 2, 3))
                np.testing.assert_array_equal(simple, results)
                np.testing.assert_array_equal(active, subset)
                self.assertTrue(subset[-1])
                self.assertTrue(subset.sum() < 256)
                self.assertGreater(sum(matched), 0)
                self.assertEqual(matched, counts)
                self.assertGreater(results[:, :, 0, 2].max(), 0.0)
                self.assertTrue((results[~subset, :, 1] == 0).all())
                with self.assertRaises(ValueError):
                    obs.measure(net, source, routes, old + 1.0, False)
