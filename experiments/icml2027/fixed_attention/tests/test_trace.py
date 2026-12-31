from hashlib import sha256
from unittest import TestCase

import torch

from fixed_attention import KeyWidth, QueryRows, Session
from fixed_attention.trace import trace, first_change
from read_incremental.tests.test_session import ids, student, tiny
from read_incremental import Session as Incremental
from read_time_131 import Session as Native


class Fingerprints(TestCase):
    @torch.inference_mode()
    def test_row_alignment_and_streaming(self):
        net = student()
        x = ids(256)
        y = ids(36)
        for cls in (Native, Incremental, KeyWidth, QueryRows, Session):
            s = tiny(cls, net, x, "D")
            expected = []

            def check_qkv(m, args, out):
                j = s.count % 32 if out.size(-2) == 32 else 0
                row = out[0, 0, j, :]
                expected.append(
                    sha256(f"{row.dtype}|{len(row)}|".encode() + row.numpy().tobytes()).hexdigest()
                )

            handle = net.body[0].qkv.register_forward_hook(check_qkv)
            try:
                next(s.teacher_forced(y[:1]))
                with trace(net, s) as rows:
                    accepted = list(s.teacher_forced(y[1:]))
            finally:
                handle.remove()
            self.assertEqual([r["body.0.qkv.output"] for r in rows], expected[1:])
            self.assertEqual(len(rows), len(accepted))
            self.assertTrue(
                all(
                    len(row) == 8 * len(net.body) and first_change(row, row) is None for row in rows
                )
            )
            self.assertFalse(net.body[0].qkv._forward_hooks)

    @torch.inference_mode()
    def test_first_change_and_cleanup(self):
        net = student()
        x = ids(256)
        with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
            a = tiny(Native, net, x, "A", 128)
            b = tiny(Native, net, x, "A", 128)
            with trace(net, a) as first:
                next(a.generate(1))
            net.body[0].down.weight.zero_()
            with trace(net, b) as second:
                next(b.generate(1))
        self.assertEqual(first_change(first[0], second[0]), "body.0.down.output")
        with self.assertRaises(ValueError):
            first_change(first[0], dict(reversed(list(second[0].items()))))
        with self.assertRaisesRegex(RuntimeError, "abort"), trace(net, b):
            raise RuntimeError("abort")
        self.assertTrue(all(not module._forward_hooks for module in net.modules()))
