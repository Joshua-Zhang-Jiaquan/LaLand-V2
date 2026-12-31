"""Generated, single-thread CPU comparisons of untouched readers and one treatment."""

from contextlib import ExitStack
import gc
from unittest import TestCase
from unittest.mock import patch

import torch

import stream_c4
from architecture import corruption, decoder
from confirmation_training.binding import bind
from cycle_four import model
from stream_c4 import audit
from stream_cast.replay import adam, exact, gradients

from decoder_layout import model as candidate


def machine(arm, mode, shared):
    torch.default_generator.manual_seed(42)
    constructor = candidate.make if shared else stream_c4.make
    net = constructor(arm, mode, "tiny", ce_chunk=13).train()
    return net, audit.optimizer(net, False)


def generated(step):
    n = 256 if step == 1 else 288
    ids = torch.randint(96, (1, n), generator=torch.Generator().manual_seed(672 + step))
    ids[:, 124:132] = ids[:, 16:24]
    answers = torch.zeros_like(ids)
    if step == 2:
        answers[:, 124:132] = 1
        answers[:, -3:] = 1
    return ids, *corruption(ids, answers, 42, decoder="ar")


def update(pair, data, group, shared):
    net, opt = pair
    opt.zero_grad(set_to_none=True)
    calls = ([[], []], [[], []], [[], []])
    segments, chunks, layouts = calls
    body = [0, 0]
    part = 0
    original, ce = net._segment, net._ce

    def entering(*args):
        segments[part].append(args[5])
        return original(*args)

    def projecting(*args):
        chunks[part].append(len(args[0]))
        return ce(*args)

    def masks(c, ok, bg):
        layouts[part].append(ok.size(1))
        return candidate.layout(c, ok, bg)

    def layer(*_):
        body[part] += 1

    with ExitStack() as stack:
        stack.enter_context(patch.object(net, "_segment", entering))
        stack.enter_context(patch.object(net, "_ce", projecting))
        if shared:
            stack.enter_context(patch.object(net, "_layout", masks))
        for module in net.body:
            handle = module.qkv.register_forward_pre_hook(layer)
            stack.callback(handle.remove)
        stack.enter_context(stream_c4.row_scope(net))
        with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
            stats = net(*data, segment=64, group=group, seeds=[42])
            loss = stats[0].sum() / data[-1].sum()
        part = 1
        loss.backward()
    raw = {k: g.detach().clone() if g is not None else None for k, g in gradients(net).items()}
    norm = torch.nn.utils.clip_grad_norm_(
        net.parameters(), 1.0, error_if_nonfinite=True, foreach=False
    )
    opt.step()
    return (
        dict(
            stats=[z.detach() for z in stats],
            ce=loss.detach(),
            raw=raw,
            clipped=gradients(net),
            norm=norm,
            segments=segments,
            chunks=chunks,
            body=body,
        ),
        layouts,
    )


class Layout(TestCase):
    def test_every_slot(self):
        # A missing history, recency only, three pages, a hole and a large background.
        ok = torch.tensor([[0, 0, 0], [1, 0, 0], [1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=torch.bool)
        ok = ok.repeat_interleave(16, -1)[None]
        bg = torch.tensor([[0, 0, 16, 160, 524208]])
        for size in ("tiny", "200m"):
            c = model.preset("F1", size)
            ratio, present, blocked = candidate.layout(c, ok, bg)
            self.assertEqual(tuple(blocked.shape), (1, 5, 1, c.n_heads // c.kv_heads * 32, 80))
            self.assertEqual(blocked.dtype, torch.bool)
            self.assertEqual(ratio.dtype, torch.float32)
            self.assertTrue(torch.equal(present.flatten(), bg.flatten() > 0))
            for b, history in enumerate(ok[0]):
                for t in range(32):
                    expected = torch.cat((~history, torch.arange(32) > t))
                    self.assertTrue((blocked[0, b, 0, t::32] == expected).all())
                    value = min(1.0, (int(history.sum()) + t + 1) / max(1, int(bg[0, b])))
                    self.assertEqual(ratio[0, b, 0, t, 0], torch.tensor(value).log())
        for bad, counts in [(ok.int(), bg), (ok[..., 1:], bg), (ok, bg.float()), (ok, bg[:, 1:])]:
            with self.assertRaises(ValueError):
                candidate.layout(c, bad, counts)

    def test_optimizer_restart(self):
        self.assertEqual(torch.get_num_threads(), 1)
        with torch.random.fork_rng(devices=[]):
            for arm in model.ARMS:
                for mode in stream_c4.MODES:
                    with self.subTest(arm=arm, mode=mode):
                        self.compare(arm, mode)
                    gc.collect()

    def compare(self, arm, mode):
        control, trial = (machine(arm, mode, shared) for shared in (False, True))
        exact(control[0].state_dict(), trial[0].state_dict(), "initial state")
        for step, group in ((1, 4), (2, 2)):
            if step == 2:

                def restart(pair, shared):
                    fn = bind(audit.restore, machine=lambda a, m: machine(a, m, shared))
                    return fn(*pair, arm, mode)

                control = restart(control, False)
                trial = restart(trial, True)
            data = generated(step)
            ref, _ = update(control, data, group, False)
            result, layouts = update(trial, data, group, True)
            exact(ref, result, "statistics, visits and gradients")
            exact(control[0].state_dict(), trial[0].state_dict(), "parameters")
            exact(adam(*control, step), adam(*trial, step), "optimizer")
            lengths = [2] * 4 + ([1] if step == 2 else [])
            self.assertEqual(layouts[0], lengths)
            self.assertGreaterEqual(len(layouts[1]), len(lengths))
            self.assertEqual(result["body"][0], len(trial[0].body) * len(lengths))
            self.assertGreaterEqual(result["body"][1], result["body"][0])
            self.assertEqual(
                result["chunks"][0], [13, 13, 13, 13, 12] * 4 if step == 1 else [0, 4, 4, 0, 3]
            )
            self.assertTrue(result["chunks"][1])
            self.assertIsNone(candidate._active.get())

    def test_causal_prefix_and_isolation(self):
        self.assertIsNot(decoder.ar_denoise, candidate._denoise)
        self.assertIs(decoder.ar_denoise.__globals__["causal_layer"], decoder.causal_layer)
        self.assertIs(candidate._denoise.__globals__["causal_layer"], candidate.causal_layer)
        net = candidate.make("H2")
        ids = generated(1)[0][:, :128]
        changed = ids.clone()
        changed[:, 75:] = (changed[:, 75:] + 11) % 96

        def hidden(x):
            captured = []
            fn = net.denoise

            def record(*args, **kwargs):
                h, *other = fn(*args, **kwargs)
                captured.append(h.detach())
                return h, *other

            with patch.object(net, "denoise", record):
                net(
                    x,
                    *corruption(x, torch.zeros_like(x), 42, decoder="ar"),
                    segment=64,
                    group=2,
                    seeds=[42],
                )
            return torch.cat(captured, 1).flatten(1, 2)

        a, b = hidden(ids), hidden(changed)
        exact(a[:, :76], b[:, :76], "right-shifted prefix with aligned copy channels")
        self.assertFalse(torch.equal(a[:, 76:], b[:, 76:]))
        with patch.object(net, "_layout", side_effect=ValueError("interrupted")):
            with self.assertRaisesRegex(ValueError, "interrupted"):
                hidden(ids)
            self.assertIsNone(candidate._active.get())
            with torch.no_grad():
                hidden(ids)
            net.eval()
            hidden(ids)

    def test_unsupported(self):
        for args in [("HF",), ("F1", "other"), ("F2", "native", "1b")]:
            with self.assertRaises(ValueError):
                candidate.make(*args)
