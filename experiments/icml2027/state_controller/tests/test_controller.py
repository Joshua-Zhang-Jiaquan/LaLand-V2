"""In-memory protocol tests. All task, clock and hardware metadata are synthetic."""

from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase

import torch

from confirmation_training.binding import bind
from cycle_four import replay
import state_controller as controller
from state_controller import checkpoints as cp
from state_loop.recipe import Recipe, design
import state_measure as m
from state_measure.tests.test_pair import fixture
import state_observe as obs
from state_profiles.tests.test_profiles import worker
from state_trial import Trial
from state_trial.order import Order
from training import train


@dataclass(frozen=True)
class Toy:
    arm: str


def serialize(model, opt, meta):
    stream = BytesIO()
    torch.save(dict(model=model.state_dict(), optimizer=opt.state_dict(), meta=meta), stream)
    return stream.getvalue()


def digest(raw):
    return sha256(raw).hexdigest()


class Generated:
    """Real CPU tensors, AdamW, typed fingerprints and Trial restore hooks, mock peers."""

    loaded = Trial.loaded
    saved = Trial.saved
    _action = Trial._action

    def __init__(self, width=131072, slot=0):
        self.plan, *pair = fixture("D2", width)
        self.template = pair[slot]
        self.identity = self.plan["identity"]
        self.spec = self.identity["spec"]
        self.mode = self.plan["order"][slot]
        self.start = start = self.spec["start"]
        self.recipe = Recipe(**design("D2", start + 120))
        self.rank = 0
        self.device = torch.device("cpu")
        self.net = torch.nn.Module()
        # Match the sample geometry only. Neither the student nor teacher is instantiated.
        toy = torch.nn.ParameterList(
            [torch.nn.Parameter(torch.ones(16) if i % 2 else torch.ones(2, 8)) for i in range(235)]
            + [torch.nn.Parameter(torch.ones(())) for _ in range(2)]
        )
        self.net.module = toy
        toy.cfg = Toy("D2")
        self.opt = train.optimizer(toy, True)
        self.advance()
        for state in self.opt.state.values():
            state["step"].fill_(start)
        self.opt.zero_grad(set_to_none=True)
        self.extra = SimpleNamespace(teacher=None)
        self.plan["initial"] = obs.fingerprints(toy, self.opt, start, gradients=False)[0]
        self.sizes = {cp.name(p): (b * k, n) for p, n, b, k in train.bundles()}
        self.releases = {key: m.digest(key) for key in self.sizes}
        self.schedule = []
        for e in self.template["events"]:
            if e["kind"] == "credit":
                at = obs.Address(
                    width, e["step"], e["packet"], e["begin"], self.releases[cp.name(e["packet"])]
                )
                self.schedule.append((at, [[w["inputs"], w["labels"]] for w in e["workers"]]))
        meta = dict(
            cp.parent(self),
            source=m.digest("synthetic-source"),
            release_sha256=m.digest("synthetic-release"),
        )
        self.files = {"parent": serialize(toy, self.opt, meta)}
        self.identity["checkpoint"] = digest(self.files["parent"])
        self._tag = m.digest(self.plan), slot
        self.order = Order(self.plan, slot, self.identity)
        self.log = []
        self.packets = []
        self.failed = False
        self.fault = None

    def advance(self):
        for p in self.net.parameters():
            p.grad = torch.full_like(p, 0.001)
        self.opt.step()

    def _boundary(self, name, observe, *, same=True):
        result = observe()
        if same:
            return result
        if name == "write-snapshot":
            return [result] + [None] * 7
        n = 7 if name == "probe-check" and self.fault == "rank" else 8
        return [deepcopy(result) for _ in range(n)]

    def read(self, role, model, opt, required, sha):
        self.log.append(("read", role))
        raw = self.files[role]
        payload = torch.load(BytesIO(raw), map_location="cpu", weights_only=True)
        model.load_state_dict(payload["model"], strict=True)
        opt.load_state_dict(payload["optimizer"])
        self.current = payload["meta"]["step"]
        if self.fault == "moment":
            next(iter(opt.state.values()))["exp_avg_sq"].neg_()
        if role == "snapshot" and self.fault == "lr":
            opt.param_groups[0]["lr"] = 1.0
        if self.fault == "blocked":
            payload["meta"]["blocked"] = self.current
        if role == "parent" and self.fault == "reset" and self.log.count(("read", role)) == 2:
            payload["meta"]["source"] = "1" * 64
        bad = self.fault == "digest" and role == "snapshot"
        return "2" * 64 if bad else digest(raw), payload["meta"]

    def write(self, model, opt, meta):
        self.log.append(("save", meta["step"]))
        raw = self.files["snapshot"] = serialize(model, opt, meta)
        back = torch.load(BytesIO(raw), map_location="cpu", weights_only=True)["meta"]
        if self.fault == "save":
            back["credit"] = "0" * 64
        if self.fault == "mutate":
            model[0].detach()[0].add_(0.001)
        return digest(raw), back

    def packet(self, name):
        self.packets.append(name)
        count, width = self.sizes[name]
        data = SimpleNamespace(
            path=Path(name),
            info=dict(count=count, width=width),
            x=SimpleNamespace(shape=(count, width)),
            rows=range(count),
        )
        return data, "0" * 64 if self.fault == "packet" else self.releases[name]

    def trace(self, device):
        def finish(net, opt, teacher):
            self.log.append(("finish", self.current))
            parts = worker(self.spec["width"])
            if self.fault == "mass":
                parts["mass_audit"]["flagged"] = 1
            if self.fault == "teacher":
                del parts["ops"]["targets"]
            return parts

        return SimpleNamespace(finish=finish)

    def __call__(self, net, opt, data, begin, n, b, step, device, recipe, targets, trace):
        assert net is self.net and opt is self.opt and targets is self.extra
        assert step == self.current + 1 and begin == replay.ROWS[step - 1]
        assert all(g["lr"] == recipe.lr(step, replay.TOKENS[step]) for g in opt.param_groups)
        i, offset = self.order.expect(step, trace is not None)
        event = deepcopy(self.template["events"][i])
        assert event["lr"] == opt.param_groups[0]["lr"]
        self.log.append((event["kind"], step))
        self.advance()
        self.current = step
        if i == 0 and self.fault == "small":
            net.module[0].detach()[0] += 1e-4
        if i == 1 and self.fault == "scalar":
            event["scores"]["grad"] += 0.01
        if i == 3 and self.fault == "sample":
            net.module[0].detach()[0] += 0.1
        if offset in (1, 2, 120):
            event["state"], key = obs.fingerprints(net.module, opt, step, gradients=True)
            for rank in event["workers"]:
                rank["sample"] = key if self.fault != "sample_pin" else "0" * 64
        self.order.append(event)
        return dict(event["scores"], width=n, batch=b, seconds=event["seconds"])

    def complete(self):
        return self.order.finish(self.identity["teacher_state"])

    def run(self):
        driver = bind(controller._drive, Trace=self.trace)
        with self._action():
            return driver(self, self.packet, self.read, self.write)


class TestController(TestCase):
    def test_both_modes_and_later_packets(self):
        for width, slot in ((131072, 0), (262144, 1), (524288, 0)):
            with self.subTest(width=width, slot=slot):
                t = Generated(width, slot)
                start = t.start
                with self.assertRaisesRegex(ValueError, "worker trial"):
                    controller.run(t, packet=t.packet, restore=t.read, save=t.write)
                body, audit = t.run()
                self.assertEqual(
                    t.log,
                    [
                        ("read", "parent"),
                        ("probe", start + 1),
                        ("probe", start + 2),
                        ("read", "parent"),
                        ("credit", start + 1),
                        ("save", start + 1),
                        ("trace", start + 2),
                        ("finish", start + 2),
                        ("read", "snapshot"),
                        *(("credit", step) for step in range(start + 2, start + 121)),
                    ],
                )
                self.assertEqual(
                    t.packets, list(dict.fromkeys(cp.name(at.packet) for at, _ in t.schedule))
                )
                self.assertEqual(audit["body_sha256"], m.digest(body))
                self.assertEqual(body["snapshot"]["loaded"], digest(t.files["snapshot"]))
                self.assertEqual(audit["execution"]["step"], start + 2)
                self.assertEqual(audit["credited_positions"], 120 * width * 16)
                self.assertEqual(audit["discarded_positions"], 3 * width * 16)
                self.assertTrue(
                    all(
                        row["exact"]
                        for step in audit["restart"]["updates"]
                        for row in step["checks"]
                    )
                )
                self.assertEqual(len(audit["trace_replay"]["checks"]), 8)
                body.update({k: t.template[k] for k in ("start_ns", "end_ns", "duration_ns")})
                _, timing = m._audit(body, t.plan, t.mode)
                self.assertTrue(timing["restart"]["exact"] and timing["trace_replay"]["exact"])
                with self.assertRaisesRegex(ValueError, "inactive trial"):
                    t.run()

    def test_tolerated_drift_is_visible(self):
        t = Generated()
        t.fault = "small"
        body, audit = t.run()
        stats = audit["restart"]["updates"][0]["checks"][0]
        self.assertFalse(stats["exact"])
        self.assertGreater(stats["max_abs"], 0)
        self.assertNotEqual(body["events"][0]["state"], body["events"][2]["state"])

    def test_incomplete_or_changed_evidence(self):
        for fault, reason in (
            ("moment", "invalid restored"),
            ("blocked", "blocked"),
            ("reset", "parent metadata"),
            ("packet", "packet release"),
            ("rank", "replay checks"),
            ("save", "save"),
            ("mutate", "resident state"),
            ("teacher", "missing execution phase"),
            ("sample_pin", "unbound restart"),
            ("digest", "restore witness"),
            ("lr", "restore"),
            ("sample", "optimizer mismatch"),
            ("scalar", "replay mismatch"),
            ("mass", "rank memory"),
        ):
            with self.subTest(fault=fault):
                t = Generated()
                t.fault = fault
                with self.assertRaisesRegex(ValueError, reason):
                    t.run()
                self.assertTrue(t.failed)
                self.assertLessEqual(len(t.order.events), 5)
                self.assertTrue(all(p.grad is None for p in t.net.parameters()))

    def test_bad_future_schedule_blocks_initial_load(self):
        t = Generated()
        t.schedule[-1], t.schedule[-2] = t.schedule[-2], t.schedule[-1]
        with self.assertRaises(ValueError):
            t.run()
        self.assertFalse(t.log)
