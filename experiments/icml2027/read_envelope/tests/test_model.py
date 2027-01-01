"""Check the theorem's object against F2's actual scan and corrected linear read."""

from unittest import TestCase
import torch
import model as block
from architecture import memory, archive
from cycle_four.model import preset
from iterative.reader import linear_read
from read_envelope import signs, weights


class Reader(TestCase):
    def test_scheduled_dimensions(self):
        for arm in ("F1", "F2", "H1", "H2"):
            c = preset(arm)
            self.assertEqual(
                (c.d_model, c.n_heads, c.kv_heads, c.dh, c.block_size, c.page_size),
                (640, 10, 2, 64, 32, 16),
            )
            self.assertEqual(
                (c.memory, c.correction, c.retrieval),
                ("additive", "surviving", "lexical"),
            )

    def test_actual_two_heads_and_adaptive_exclusions(self):
        # Use a page coordinate for each value so individual masses are observable.
        n, h, d, p = 12, 2, 64, 16
        logits = [
            [[(i + 1 if j == (i + r) % d else 1) for j in range(d)] for r in range(h)]
            for i in range(n)
        ]
        k = (
            torch.tensor(logits)
            .float()
            .log()[None, :, :, None]
            .expand(1, n, h, p, d)
            .contiguous()
        )
        v = torch.eye(d)[:n][None, :, None, None, :].expand_as(k).contiguous()
        pages = block.state_of(k, v)
        scan = memory.scan(pages, None, None)
        pos = torch.arange(0, n, 2)
        queries = [[1 + (j % 3 == a) for j in range(d)] for a in range(3)]
        q = (
            torch.tensor(queries)
            .float()
            .log()[None, None, None]
            .expand(1, n // 2, h, 3, d)
        )
        past = int(pos[-1])
        # Verify the final query excludes the clean tokens in its own block.
        self.assertEqual(past, 10)
        heads = [[signs(logits[i][r]) for i in range(past)] for r in range(h)]
        for removed in ((), (0,), (0, 7), (7, 3)):
            chosen = torch.full((1, n // 2, 2), -1)
            if removed:
                chosen[0, -1, : len(removed)] = torch.tensor(removed)
            state, _, _, _, size = memory.partition(
                scan,
                pos,
                chosen,
                archive.Pages.append(None, k),
                archive.Pages.append(None, v),
                "surviving",
            )
            for raw, count, excluded in (
                (scan.full, pos[None] * p, ()),
                (state, size, (*removed, past - 1)),
            ):
                out = linear_read(q, raw, count)
                self.assertEqual(int(count[0, -1]), p * (past - len(excluded)))
                self.assertFalse(bool(out[:, 0].any()))
                expected = torch.tensor(
                    [
                        [
                            [float(x) for x in weights(rows, z, excluded)]
                            for z in queries
                        ]
                        for rows in heads
                    ]
                )
                torch.testing.assert_close(
                    out[0, -1, :, :, :past], expected, atol=1e-6, rtol=1e-6
                )
                self.assertFalse(bool(out[0, -1, :, :, past:].any()))
