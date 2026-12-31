"""Invented inputs, small CPU state and explicitly synthetic worker metadata."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import torch

import state_measure as m
from state_measure.tests.test_pair import fixture
from state_observe import (
    Address,
    Clock,
    RankUpdate,
    assemble,
    expected,
    fingerprints,
    memory,
    sampler,
    teacher_hash,
)
from state_observe.rank import _inspect, _observe, _counters
from training.objective import inputs
from training.qualification import sample
from stream_update.state import fingerprint

N = 131072
G = 1 << 30


class Generated:
    def __init__(self, begin):
        self.rows = [None] * begin
        for j in range(16):
            # Rank zero gets both a linked first row and a linked second row.
            linked = j in (0, 1, 3, 8)
            answers = (
                [(N - 1952 + 128 * k, N - 1948 + 128 * k) for k in range(16)] if linked else []
            )
            self.rows.append(dict(task="span" if linked else "plain", answers=answers))

    def get(self, i):
        ids = np.arange(N, dtype=np.int64) + i
        flag = np.zeros(N, dtype=bool)
        for a, b in self.rows[i]["answers"]:
            flag[a:b] = True
        return ids, flag


def at(row):
    return Address(
        row["width"], row["step"], row["packet"], row["begin"], m.digest(["packet", row["packet"]])
    )


def parts(plan, mode, index, event):
    common = {k: v for k, v in event.items() if k not in ("workers", "elapsed_ns")}
    return [
        dict(plan=m.digest(plan), mode=mode, index=index, worker=w, common=deepcopy(common))
        for w in event["workers"]
    ]


def trusted(event):
    return [[w["inputs"], w["labels"]] for w in event["workers"]]


class State(unittest.TestCase):
    def test_complete_state_stride_and_counter(self):
        # A vector with stride two leaves some gradient entries outside the sample.
        model = torch.nn.ParameterList(
            [torch.nn.Parameter(torch.ones(37))]
            + [torch.nn.Parameter(torch.ones(16)) for _ in range(234)]
            + [torch.nn.Parameter(torch.zeros(())) for _ in range(2)]
        )
        opt = torch.optim.AdamW(model.parameters(), lr=0.001)
        for p in model.parameters():
            p.grad = torch.ones_like(p)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
        opt.step()
        full, key = fingerprints(model, opt, 1, gradients=True)
        gradients = torch.cat([model[0].grad[:32:2]] + [p.grad.view(-1) for p in list(model)[1:]])
        self.assertEqual(
            key, fingerprint(dict(qualification=sample(model, opt), clipped_gradients=gradients))
        )
        self.assertEqual(full["model"], fingerprint(model.state_dict()))
        self.assertEqual(full["parameter_tensors"], 237)
        self.assertEqual((full, key), fingerprints(model, opt, 1, gradients=True))
        with self.assertRaises(ValueError):
            fingerprints(model, opt, 1, gradients=False)
        model[0].grad[1].neg_()
        changed, probe = fingerprints(model, opt, 1, gradients=True)
        self.assertEqual(key, probe)
        self.assertNotEqual(full["gradients"], changed["gradients"])
        model[-1].grad.neg_()
        other, probe = fingerprints(model, opt, 1, gradients=True)
        self.assertNotEqual(probe, key)
        self.assertNotEqual(full["gradients"], other["gradients"])
        opt.zero_grad(set_to_none=True)
        self.assertEqual(
            fingerprints(model, opt, 1, gradients=False), (dict(full, gradients=None), None)
        )
        opt.state[model[0]]["exp_avg"][0] += 1
        self.assertNotEqual(
            full["moments"], fingerprints(model, opt, 1, gradients=False)[0]["moments"]
        )
        opt.state[model[-1]]["step"].fill_(2)
        with self.assertRaises(ValueError):
            fingerprints(model, opt, 1, gradients=False)

    def test_teacher(self):
        t = torch.nn.Linear(2, 2).eval().requires_grad_(False)
        before = teacher_hash(t)
        t.weight.add_(1)
        self.assertNotEqual(teacher_hash(t), before)
        t.register_buffer("target_basis", torch.ones(2), persistent=False)
        self.assertNotIn("target_basis", t.state_dict())
        frozen = teacher_hash(t)
        t.target_basis.neg_()
        self.assertNotEqual(frozen, teacher_hash(t))
        t.train()
        with self.assertRaises(ValueError):
            teacher_hash(t)
        t.eval()
        t.weight[0, 0] = float("nan")
        with self.assertRaises(ValueError):
            teacher_hash(t)


class Work(unittest.TestCase):
    def setUp(self):
        self.plan, first, _ = fixture()
        self.event = first["events"][5]  # Credit three, away from full-state observations.
        self.at = at(self.event)
        self.data = Generated(self.at.begin)
        self.recipe = SimpleNamespace(model="research", architecture={"decoder": "ar"}, seed=42)
        self.teacher = torch.zeros(1, dtype=torch.bfloat16).expand(1, N, 640)

    def native(self, rank, bad=None):
        a, e = self.at, self.event
        net = SimpleNamespace(module=torch.nn.Linear(1, 1))
        obs = RankUpdate(
            self.plan, identity=self.plan["identity"], mode="native", index=5, rank=rank, address=a
        )
        for member in a.members(rank):
            rows, linked, seeds = inputs(
                self.data, a.begin, [member], a.step, torch.device("cpu"), self.recipe
            )
            net.require_backward_grad_sync = member >= 8 or bad == "sync"
            if bad == "seed":
                seeds[0] += 1
            with obs.row(net, [member], rows, linked, seeds, self.teacher):
                if bad == "mutate":
                    rows[0][0, 0] += 1
        metrics = dict(e, **e["scores"], answer_count=256)
        w = e["workers"][rank]
        opt = SimpleNamespace(param_groups=[{"lr": e["lr"]}])
        return obs.finish(opt, metrics, seconds=w["seconds"], memory=w["memory"])

    def test_real_inputs_and_native_rank_order(self):
        known = [expected(self.data, self.at, i) for i in range(8)]
        observed = [self.native(r) for r in range(8)]
        row = assemble(
            self.plan, "native", 5, observed, expected=known, elapsed_ns=self.event["elapsed_ns"]
        )
        self.assertEqual(trusted(row), known)
        self.assertEqual(row["workers"][0]["work"]["empty_tiles"], 62)
        self.assertEqual(row["workers"][1]["work"]["ce_targets"], N + 64)
        self.assertEqual(row["workers"][2]["labels"], [0, 0])
        self.assertEqual(row["answer_count"], 256)
        known[1][0] = m.digest("other")
        with self.assertRaises(ValueError):
            assemble(
                self.plan,
                "native",
                5,
                observed,
                expected=known,
                elapsed_ns=self.event["elapsed_ns"],
            )

    def test_address_packet(self):
        a = self.at
        self.data.path = Path(f"part-{a.packet:05d}")
        self.data.info = {"width": N, "count": len(self.data.rows)}
        pins = {self.data.path.name: a.release}
        self.assertEqual(Address.reviewed(self.data, pins, step=a.step, begin=a.begin), a)
        with self.assertRaises(ValueError):
            Address.reviewed(self.data, {}, step=a.step, begin=a.begin)

    def test_input_failures(self):
        for issue in ("sync", "seed", "mutate"):
            with self.subTest(issue=issue), self.assertRaises(ValueError):
                self.native(0, issue)
        self.data.rows[self.at.begin]["answers"][0] = (0, 4)
        with self.assertRaises(ValueError):
            expected(self.data, self.at, 0)
        with self.assertRaises(ValueError):
            Address(N, self.at.step, self.at.packet, self.at.begin + 16, self.at.release)

    def test_real_mirror_counts(self):
        from state_device import Candidate, row_scope
        from state_joint.audit import fixture as generated, settings
        from training import objective

        req = Candidate(
            arm="D2", size="tiny", width=256, mode="cpu_mirror", device=torch.device("cpu")
        )
        net = req.make()
        data, target = generated(1)
        cfg = settings("D2")
        i = next(j for j, row in enumerate(data.rows) if row["answers"])
        batch = objective.Batch.from_rows(data.rows, 256)
        rows, flag, seeds = req.inputs(data, 0, [i], 1, req.device, cfg)
        initial = net.witness.copy()
        with row_scope(net) as counts:
            with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
                out = net(*rows, segment=64, group=2, teacher=target[i : i + 1], seeds=seeds)
                loss, _ = objective.combine(out, flag, batch, cfg, 1)
            loss.backward()
        seen = _counters(counts, initial, net.witness)
        self.assertEqual(
            seen,
            dict(
                casts=1,
                backward=1,
                forward=4,
                replay=4,
                projections=2 * batch.labels,
                derivatives=3,
                empty=1,
                empty_replay=1,
            ),
        )

    def test_candidate_cpu_plan(self):
        # Build only the registered AR input adapters. No student or teacher forward.
        from state_loop import recipe
        from state_scale import inputs as planned

        c = recipe.Recipe(**recipe.design("P2"))
        a = self.at
        hashes = []
        for member in (1, 9):
            x, linked, seeds = planned(self.data, a.begin, [member], a.step, torch.device("cpu"), c)
            captured = _observe(x, linked, True, N, "P2", seeds[0])
            hashes.append(_inspect(captured, N))
            x[-1].row.index[0] += 1
            with self.assertRaises(ValueError):
                _inspect(captured, N)
        self.assertEqual(a.pair(1, hashes), expected(self.data, a, 1))
        counters = SimpleNamespace(casts=1, backward=1, forward=32, replay=32, projections=128)
        before = dict(backward=7, empty=2, empty_replay=5)
        after = dict(backward=8, empty=33, empty_replay=36)
        self.assertEqual(_counters(counters, before, after)["derivatives"], 1)
        with self.assertRaises(ValueError):
            _counters(counters, after, before)


class Assembly(unittest.TestCase):
    def test_synthetic_pair_roundtrip(self):
        plan, a, b = fixture("D2", 524288, True)
        sequence = [(at(x), trusted(x)) for x in a["events"] if x["kind"] == "credit"]
        self.assertEqual(sampler(sequence), plan["sampler"])
        for index in (1, 5):
            bad = deepcopy(sequence)
            bad[index] = bad[0]
            with self.assertRaises(ValueError):
                sampler(bad)
        for record in (a, b):
            mode = record["mode"]
            for i, row in enumerate(record["events"]):
                result = assemble(
                    plan,
                    mode,
                    i,
                    parts(plan, mode, i, row),
                    expected=trusted(row),
                    elapsed_ns=row["elapsed_ns"],
                )
                self.assertEqual(row, result)
                record["events"][i] = result
        report = m.compare(plan, a, b, pins=[m.digest(x) for x in (plan, a, b)])
        self.assertTrue(report["observed_exact"])
        self.assertFalse(report["approved"])

    def test_disagreement(self):
        plan, _, b = fixture()
        event = b["events"][0]
        for corrupt in (
            lambda p: p.pop(),
            lambda p: p.reverse(),
            lambda p: p[1]["worker"].update(sample=m.digest("another")),
            lambda p: p[0]["common"]["state"].update(groups=m.digest("wrong")),
            lambda p: p[7]["worker"].update(seconds=99.0),
            lambda p: p[2]["worker"]["candidate"].update(casts=1),
            lambda p: p[4]["worker"]["memory"].update(active=1),
        ):
            batch = parts(plan, b["mode"], 0, deepcopy(event))
            corrupt(batch)
            with self.assertRaises(ValueError):
                assemble(
                    plan,
                    b["mode"],
                    0,
                    batch,
                    expected=trusted(event),
                    elapsed_ns=event["elapsed_ns"],
                )


class Timing(unittest.TestCase):
    def test_wall_and_order(self):
        calls = []
        t = Clock(
            monotonic_ns=iter([0, 10, 260, 280, 300]).__next__, unix_ns=iter([400, 700]).__next__
        )
        t.begin(lambda: calls.append("reset"))
        self.assertEqual(t.stop(lambda: calls.append("sync")), 250 / 1e9)
        self.assertEqual(calls, ["reset", "sync"])
        self.assertEqual(t.mark(270 / 1e9), 280)
        self.assertEqual(t.finish(), dict(start_ns=400, end_ns=700, duration_ns=300))
        with self.assertRaises(ValueError):
            t.begin(lambda: None)

    def test_bad_maximum_and_drift(self):
        for slow, end in ((1e-10, 30), (1.0, 30), (2e-9, 4 * 10**9)):
            t = Clock(
                monotonic_ns=iter([0, 5, 7, 10, 20]).__next__, unix_ns=iter([10, end]).__next__
            )
            t.begin(lambda: None)
            t.stop(lambda: None)
            with self.assertRaises(ValueError):
                t.mark(slow)
                t.finish()

    def test_active_and_current(self):
        s = {
            "allocated_bytes.all.peak": 30 * G,
            "active_bytes.all.peak": 32 * G,
            "reserved_bytes.all.peak": 40 * G,
            "reserved_bytes.all.current": 35 * G,
        }
        m1 = memory(s, free=42 * G, total=80 * G, capacity=80 * G, busy_percent=87)
        with self.assertRaises(ValueError):
            memory(s, free=42 * G, total=80 * G, capacity=79 * G)
        self.assertEqual(m1["busy"], 0.87)
        self.assertEqual(m1["used"], 38 * G)
        self.assertIsNone(memory(s, free=42 * G, total=80 * G, capacity=80 * G)["busy"])
        for free, busy in ((60 * G, 90), (42 * G, False), (42 * G, 101)):
            with self.assertRaises(ValueError):
                memory(s, free=free, total=80 * G, capacity=80 * G, busy_percent=busy)
