"""Generated recipients and tiny F2 weights only. No endpoint access."""

from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from confirmation_training.binding import bind
from donor_65.score import read
from matched_remote.tests.test_observation import fixture
from short_endpoint import local


def tiny():
    with torch.random.fork_rng(devices=[]):
        net, x = fixture()
    row = np.zeros(524288, dtype="<u4")
    row[-4096:] = x[0, -4096:].numpy()
    return (
        net,
        np.frombuffer(row.tobytes(), dtype="<u4"),
        bind(local.measure, SIZE="tiny"),
    )


def bf16():
    return torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False)


class Local(TestCase):
    @torch.inference_mode()
    def test_single_native_prefill_and_remote_isolation(self):
        net, ids, run = tiny()
        before = ids.tobytes()
        changed = ids.copy()
        changed[:-4096] = 42
        changed.flags.writeable = False
        x = torch.from_numpy(ids[-4096:].astype(np.int64))[None]
        with bf16():
            _, expected, _ = read(net, x, net.commit(x[:, :-256]))
            self.assertFalse(torch.equal(expected[0], expected[1]))
            for audit, recipient in ((False, ids), (True, ids), (False, changed)):
                with (
                    patch.object(net, "commit", wraps=net.commit) as commit,
                    patch.object(net, "logits", wraps=net.logits) as logits,
                ):
                    values = run(net, recipient, audit=audit)
                commit.assert_called_once()
                self.assertTrue(torch.equal(commit.call_args.args[0], x[:, :3840]))
                self.assertEqual(logits.call_count, 8 if audit else 4)
                self.assertEqual(values.shape, (256,))
                self.assertEqual(values.dtype, np.float32)
                self.assertTrue(values.flags.owndata)
                np.testing.assert_array_equal(values, expected[0].numpy())
        self.assertEqual(ids.tobytes(), before)

    @torch.inference_mode()
    def test_audit_rejects_changed_order_and_changed_current_logit(self):
        net, ids, run = tiny()
        raw = net.logits
        calls = 0

        def perturbed(h):
            nonlocal calls
            calls += 1
            logits = raw(h)
            # Second tile on the altered pass, exactly the first edited target.
            if calls == 6:
                logits[107 - 64, 0] += 1
            return logits

        with bf16():
            reversed_order = bind(
                run, _ordered=lambda x, v: local._ordered(x, v).flip(-1)
            )
            with self.assertRaisesRegex(ValueError, "crop order"):
                reversed_order(net, ids, audit=True)
            with (
                patch.object(net, "logits", perturbed),
                self.assertRaisesRegex(ValueError, "causal prefix"),
            ):
                run(net, ids, audit=True)

    def test_guards_precede_prefill(self):
        net, ids, run = tiny()
        bad = ids.copy()
        bad[0] = net.cfg.text_vocab
        bad.flags.writeable = False
        swapped = ids.astype(">u4")
        swapped.flags.writeable = False
        strided = np.repeat(ids, 2)[::2]
        strided.flags.writeable = False
        with patch.object(
            net, "commit", side_effect=AssertionError("unexpected prefill")
        ):
            with bf16(), self.assertRaises(ValueError):
                run(net, ids, audit=False)
            with torch.inference_mode():
                with self.assertRaises(ValueError):
                    run(net, ids, audit=False)
                with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=True):
                    with self.assertRaises(ValueError):
                        run(net, ids, audit=False)
            with torch.inference_mode(), bf16():
                for row in (ids.copy(), ids[:-1], ids[None], swapped, strided, bad):
                    with self.assertRaises(ValueError):
                        run(net, row, audit=False)
                with self.assertRaises(ValueError):
                    run(net, ids, audit=1)
                with self.assertRaises(ValueError):
                    local.measure(net, ids, audit=False)  # Tiny is never the endpoint.
                with patch.object(torch, "get_num_threads", return_value=2):
                    with self.assertRaises(ValueError):
                        run(net, ids, audit=False)
                token = local.feedback_enabled.set(False)
                try:
                    with self.assertRaises(ValueError):
                        run(net, ids, audit=False)
                finally:
                    local.feedback_enabled.reset(token)
                net.refiner.train()
                with self.assertRaises(ValueError):
                    run(net, ids, audit=False)

    @torch.inference_mode()
    def test_output_validation(self):
        net, ids, run = tiny()
        with bf16(), patch.object(net, "commit", return_value=object()):
            for invalid in (
                torch.zeros((1, 256)),
                torch.zeros((2, 256), dtype=torch.float64),
                torch.full((2, 256), float("nan")),
                torch.full((2, 256), -1.0),
            ):
                with (
                    patch.object(
                        local.score, "read", return_value=(None, invalid, None)
                    ),
                    self.assertRaisesRegex(ValueError, "invalid native pointer loss"),
                ):
                    run(net, ids, audit=False)
