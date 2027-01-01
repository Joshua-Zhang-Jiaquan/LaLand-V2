"""Real generated rows including sparse labels, carried memory and AdamW."""

from contextlib import nullcontext
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

import torch

from replay_row import Session
from state_device import Candidate, row_scope
from state_joint.audit import settings, fixture, reference
from stream_cast.replay import adam, exact, gradients
from training import objective


def fresh(arm="D2", width=256):
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(42)
        return Candidate(arm=arm, size="tiny", width=width, device=torch.device("cpu"), mode="cpu_mirror").make()


def step(m, optimizer, study, sample, number):
    cfg = settings("D2")
    data, target = sample
    batch = objective.Batch.from_rows(data.rows, target.size(1))
    expected = target.clone()
    records = []
    optimizer.zero_grad(set_to_none=True)
    for group in optimizer.param_groups:
        group["lr"] = cfg.lr(number, number * 524288)
    with study.active() if study is not None else nullcontext():
        for member in range(batch.size):
            row, flag, seeds = m._candidate.inputs(data, 0, [member], number, torch.device("cpu"), cfg)
            with row_scope(m):
                with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
                    out = m(*row, segment=64, group=2, seeds=seeds, teacher=target[member:member+1])
                    loss, stats = objective.combine(out, flag, batch, cfg, 1)
                loss.backward()
            records.append(([v.detach() for v in (*out, loss, stats)], deepcopy(gradients(m))))
        norm = torch.nn.utils.clip_grad_norm_(m.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
    exact(target, expected, "changed teacher")
    return records, norm, gradients(m), m.state_dict(), adam(m, optimizer, number)


class Tests(TestCase):
    def test_two_complete_updates(self):
        a, b = fresh(), fresh()
        oa = reference.optimizer(a, False)
        ob = reference.optimizer(b, False)
        state = torch.random.get_rng_state()
        session = Session(b)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), state))
        exact(a.state_dict(), b.state_dict(), "initial weights")
        for n in (1, 2):
            # The same fixed shape is required. The second step has fresh
            # gradients because the parameters and schedule have advanced.
            sample = fixture(1)
            left = step(a, oa, None, sample, n)
            right = step(b, ob, session, sample, n)
            exact(left, right, "statistics, gradients, clipping, AdamW and weights")
            self.assertEqual(a.witness, b.witness)
            self.assertEqual(session.counts(), dict(rows=n*4, initial=n*16, reused=n*16, backward=n*16))
            for name in ("one_row", "denoise", "prepare"):
                self.assertNotIn(name, vars(b))

    def test_abort_and_reject(self):
        b = fresh()
        session = Session(b)
        with self.assertRaisesRegex(RuntimeError, "injected"):
            with session.active(), row_scope(b):
                self.assertIn("denoise", vars(b))
                raise RuntimeError("injected")
        for name in ("one_row", "denoise", "prepare"):
            self.assertNotIn(name, vars(b))
        self.assertIsNone(b._lease)
        self.assertFalse(b._in_row)
        self.assertEqual(session.counts()["rows"], 0)
        with self.assertRaises(ValueError), session.active():
            pass
        with self.assertRaises(ValueError):
            Session(fresh("P1"))
        with self.assertRaises(ValueError):
            Session(fresh(width=288))

    def test_no_shadow_or_nested_lease(self):
        b = fresh()
        session = Session(b)
        with session.active():
            with self.assertRaises(ValueError), session.active():
                pass
        with patch.object(b, "denoise", b.denoise):
            with self.assertRaisesRegex(ValueError, "shadowed"), session.active(), row_scope(b):
                pass
        self.assertNotIn("one_row", vars(b))
