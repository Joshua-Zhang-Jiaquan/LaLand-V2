"""Tiny generated CPU rows, no checkpoint or corpus."""

from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from cycle_four.model import make
from donor_65.score import read
from matched_remote import EXCHANGE, GUARD, LENGTH, PAGE_SHIFT, SHORT, TARGETS
from matched_remote.observation import _paired, _primary, history, measure
from source_131 import observation as original


def fixture():
    torch.default_generator.manual_seed(42)
    net = make("F2", "tiny").eval()
    pages = torch.randint(32, (2, 768, 16))
    # Make exact hits in the exchanged region, recipient guard, and crop.
    for j, page in enumerate((100, 256, 512)):
        key = torch.arange(40 + 16 * j, 56 + 16 * j)
        pages[0, 751 + 2 * j] = key
        pages[0, page] = key
    return net, pages.flatten(1)


class Paired(TestCase):
    def test_bounds(self):
        self.assertEqual((LENGTH, SHORT, GUARD, TARGETS), (524288, 262144, 4096, 256))
        self.assertEqual((EXCHANGE, PAGE_SHIFT), (258048, 16384))
        self.assertEqual(LENGTH - TARGETS - (EXCHANGE - 1), 265985)
        self.assertEqual(original.GUARD, 256)
        x = torch.arange(2 * 12288).view(2, 12288)
        self.assertTrue(
            torch.equal(history(x, 1, 0, 4096), torch.cat((x[1:, :4096], x[:1, 4096:]), 1))
        )
        with self.assertRaisesRegex(ValueError, "524K"):
            measure(None, x)

    @torch.inference_mode()
    def test_ordered_arms(self):
        net, x = fixture()
        before = x.clone()
        sizes = []
        commit = net.commit

        def counted(ids, *args, **kwargs):
            sizes.append(ids.size(1))
            return commit(ids, *args, **kwargs)

        with patch.object(net, "commit", counted):
            raw, flags, routes = _paired(net, x, tail=4096, audit=True)
        self.assertEqual(sizes, [3840, 3840] + [4096, 4096, 3840, 12032, 4096, 3840, 12032] * 2)
        self.assertTrue(torch.equal(x, before))
        self.assertEqual(raw.shape, (2, 18, 256))
        self.assertEqual(flags.shape, (2, 7, 8))
        self.assertEqual(np.asarray(routes).shape, (2, 3, 8, 2))
        self.assertFalse(flags[:, 6].any())
        np.testing.assert_array_equal(raw[:, 10], raw[:, 17])
        self.assertEqual([v[0] for v in routes[0][1][:3]], [100, 256, 512])
        self.assertEqual(net.encoder[0].window, 256)
        with patch.object(net.encoder[0], "window", GUARD):
            with self.assertRaisesRegex(ValueError, "aligned reciprocal F2"):
                _paired(net, x, tail=4096, audit=False)
        ordinary = _paired(net, x, tail=4096, audit=False)
        np.testing.assert_array_equal(raw, ordinary[0])
        np.testing.assert_array_equal(flags, ordinary[1])
        self.assertEqual(routes, ordinary[2])
        with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
            for dest in (0, 1):
                cropped = x[dest : dest + 1, 8192:]
                near, short, _ = read(net, cropped, net.commit(cropped[:, :-256]))
                np.testing.assert_array_equal(raw[dest, :2], short.numpy())
                forced = near + 512
                self.assertEqual(routes[dest][0], forced[0].tolist())
                for swap, k in enumerate((4, 11)):
                    donor = dest ^ swap
                    view = torch.cat((x[donor : donor + 1, :4096], x[dest : dest + 1, 4096:]), 1)
                    state = net.commit(view[:, :-256])
                    chosen, native, _ = read(net, view, state)
                    _, counter, _ = read(net, view, state, forced)
                    zero = read(net, view, state, forced, True)
                    self.assertEqual(routes[dest][1 + swap], chosen[0].tolist())
                    np.testing.assert_array_equal(raw[dest, k : k + 2], native.numpy())
                    np.testing.assert_array_equal(raw[dest, k + 4 : k + 6], counter.numpy())
                    np.testing.assert_array_equal(raw[dest, k + 6], zero.numpy())
                    expected = torch.stack(
                        (
                            (chosen < 256).any(-1),
                            ((chosen >= 256) & (chosen < 512)).any(-1),
                            (chosen != forced).any(-1),
                        )
                    )[:, 0]
                    np.testing.assert_array_equal(
                        flags[dest, 3 * swap : 3 * swap + 3], expected.numpy()
                    )

    @torch.inference_mode()
    def test_reject_reversed_pair_and_current_slot_leak(self):
        net, x = fixture()
        view = x[:1]
        with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
            prefix = net.commit(view[:, :-256])
            near, _, _ = read(net, view[:, 8192:], net.commit(view[:, 8192:-256]))
            forced = near + 512
            with self.assertRaisesRegex(ValueError, "crop order"):
                _primary(net, view, prefix, 8192, forced.flip(-1), False)
            logits = net.logits
            calls = 0

            def leaky(h):
                nonlocal calls
                calls += 1
                result = logits(h)
                if calls == 6:
                    # First edited vocabulary row only. Earlier losses still match.
                    result[43, 0] += 1
                return result

            with (
                patch.object(net, "logits", leaky),
                self.assertRaisesRegex(ValueError, "causal prefix"),
            ):
                _primary(net, view, prefix, 8192, forced, True)
