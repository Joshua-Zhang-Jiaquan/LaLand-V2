"""Fabricated component evidence and scheduler records. No framework or service."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from generated_device.tests.test_verify_result import pin
from graph_device import allocation as graph
from graph_device.tests import test_device as before
from reuse_summary.tests.test_summary import reports
from stable_device.tests.test_evidence import policy
from sustained_protocol.tests.test_chain import put
from unit_device.tests.test_device import START, END, HARDWARE
from reuse_device import allocation, bundle, entry


def review():
    return dict(before.review(True), version="reuse-d2-v1", prior=dict(entry.PRIOR))


def clock():
    return dict(usable_for_feasibility=True, matches_arithmetic=True, approved=False,
                synthetic=True, credit_hours=0, rates={"synchronized": {"ci95": [135000, 137845]}})


class Authorization(TestCase):
    def test_only_one_booking(self):
        x = entry.spec()
        self.assertEqual((x["minutes"], x["world"], x["priority"], x["seed"]), (20, 8, 4, 42))
        self.assertEqual(x["branches"], ["encoder", "refresh"]*4)
        self.assertFalse(x["approved"] or x["training"] or x["credit_hours"])
        here = Path(entry.__file__).parent
        self.assertTrue(all((here.parent/p).is_file() for p in entry.MODULES))
        for name, key in [(here, "protocol"), (here.parent/"encoder_unit", "encoder"),
                          (here.parent/"refresh_unit", "refresh")]:
            self.assertEqual(entry.raw(name/"DESIGN.md"), x[key])
        row = review()
        entry.check_review(row)
        for changed in (dict(row, version="graph-rate-d2-v1"), dict(row, qr7=40),
                        dict(row, before=8), dict(row, prior=dict(entry.PRIOR, receipt=pin("x"))),
                        dict(row, closed={}), dict(row, approved=True)):
            with self.assertRaises(ValueError):
                entry.check_review(changed)

    def test_clock_and_timers(self):
        for margin in (120, 75, 1):
            with patch.object(entry, "time_ns", return_value=START + (1200-margin)*10**9):
                with self.assertRaises(ValueError):
                    entry.remaining(START, 20, margin)
                self.assertEqual(entry.remaining(START+1, 20, margin), 1e-9)
        with patch.object(entry, "time_ns", return_value=START):
            for t, minutes, m in [(START, 30, 1), (START, 20., 1), (START, 20, 0),
                                  (START, 20, True), (START+1, 20, 1)]:
                with self.assertRaises(ValueError):
                    entry.remaining(t, minutes, m)
            alarm = Mock(SIG_DFL=0)
            alarm.getsignal.return_value = 0
            alarm.getitimer.return_value = (0., 0.)
            entry.bind(entry.arm_rank, signal=alarm)(START, 20)
            alarm.setitimer.assert_called_once_with(alarm.ITIMER_REAL, 1125.)
            proc = Mock()
            proc.Popen.return_value.wait.return_value = 0
            stub = entry.bind(entry.supervise, subprocess=proc, launch_environment=lambda _: {})
            stub(["fake"], None, None, START, 20)
            proc.Popen.return_value.wait.assert_called_once_with(timeout=1080.)
        with self.assertRaises(ValueError):
            entry.base._remaining(START, 20, 1)

    def test_prior_charges_and_new_attempt(self):
        raw, args = before.paid()
        states = raw["states"]
        for slot, key, seconds in ((graph.SLOT, "five", 458), (graph.SPEED, "six", 1908)):
            states[slot] = dict(id=key, hours=round(seconds*8/3600, 5), status="job_succeeded")
        args.update(integrated="five", throughput="six")
        self.assertEqual(allocation.scope(raw, **args)["with_proposal"], 40)
        for slot in [graph.original.SLOT, graph.strict.SLOT, graph.strict.SPEED, graph.units.SLOT,
                     graph.SLOT, graph.SPEED]:
            for fields in [dict(id="bad"), dict(hours=1.12), dict(status="job_running")]:
                x = deepcopy(raw)
                x["states"][slot].update(fields)
                with self.assertRaises(ValueError):
                    allocation.scope(x, **args)
        states[allocation.SLOT] = dict(id="seven", status="job_queuing", hours=2.66667)
        raw.update(research_committed=40, committed=48)
        with self.assertRaises(ValueError):
            allocation.scope(raw, **args)
        self.assertEqual(allocation.scope(raw, **args, diagnostic="seven")["original"], 8)
        raw.update(research_committed=32, committed=40)
        states[allocation.SLOT].update(status="job_succeeded", hours=0.35)
        self.assertEqual(allocation.scope(raw, **args, diagnostic="seven")["original"], 0)
        states[entry.RID+"/002"] = dict(states[allocation.SLOT], id="eight")
        with self.assertRaises(ValueError):
            allocation.scope(raw, **args, diagnostic="seven")

    def test_standalone_hold_and_pause(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            pilot = root/"pilot"
            (root/"hl-next16").mkdir()
            with self.assertRaises(ValueError):
                entry.live(pilot)
            (root/"hl-next16/hold").touch()
            entry.live(pilot)
            work = entry.root_for(pilot)/"ledger"/entry.RID/"001"
            work.mkdir(parents=True)
            for p in (work, work.parent, entry.root_for(pilot), entry.prior_for(pilot)):
                p.mkdir(parents=True, exist_ok=True)
                (p/"pause").symlink_to("missing")
                with self.assertRaises(ValueError):
                    entry.live(pilot)
                (p/"pause").unlink()


class Assemblies(TestCase):
    def test_base_gate(self):
        bundle.threshold(clock())
        for k in ("synthetic", "usable_for_feasibility", "matches_arithmetic", "approved", "credit_hours"):
            with self.assertRaises(ValueError):
                bundle.threshold(dict(clock(), **{k: not clock()[k]}))
        for v in (True, 0, 169454, float("inf"), float("nan")):
            row = clock()
            row["rates"]["synchronized"]["ci95"][1] = v
            with self.assertRaises(ValueError):
                bundle.threshold(row)

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        p = self.p = Path(tmp.name)
        self.prior = dict(torch="test", allocation=HARDWARE, stability=policy(),
                          initial=dict(teacher=bundle.TEACHER), updates=[dict(data=bundle.DATA)])
        self.cfg = dict(review(), trial=put(p, "spec", entry.spec()))
        self.meta = dict(commit=pin("new commit"), release=self.cfg["release"],
                         spec=self.cfg["trial"], review=put(p, "review", self.cfg),
                         name=allocation.SLOT, before=0, inputs={}, phase="diagnose", created=1)
        self.key = put(p, "manifest", self.meta)
        self.rows = []
        for i, result in enumerate(x for pair in zip(*reports()) for x in pair):
            device = dict(device=pin(i), flags=policy(), **HARDWARE)
            row = dict(rank=i, result=result, branch=entry.spec()["branches"][i],
                       start_ns=START+1, end_ns=END-1, hardware=device, manifest=self.key)
            put(p, f"unit-{i}", row)
            self.rows.append(row)

    def gather(self):
        return bundle.gather(self.p, self.key, self.prior, START, END)

    def test_replay(self):
        p = self.p
        report, summary = self.gather()
        self.assertEqual(summary["decision"], dict(teacher="captured", decoder="refresh",
                                                   integration_candidate=True))
        put(p, "entered", dict(manifest=self.key, started_ns=START))
        put(p, "exit", dict(manifest=self.key, entered_ns=START, status=0, ended_ns=END))
        put(p, "report", report)
        put(p, "summary", summary)
        (p/"worker.log").touch(mode=0o600)
        previous = Path("/example/ledger/timing/001")
        h = entry.PRIOR
        old = dict(commit=entry.PREVIOUS[0], release=entry.PREVIOUS[1], review=pin("old review"))
        records = [(old, h["ticket"]), (dict(closed=self.cfg["closed"]), old["review"]),
                   (self.prior, h["report"])]
        witness = (clock(), h["receipt"])
        digest = sha256(entry.canonical(dict(summary=clock(), receipt=h["receipt"])) + b"\n").hexdigest()
        with patch.object(bundle, "_blob", side_effect=records*6), patch.object(
                bundle.prior_run, "replay_timing", return_value=witness), patch.object(
                bundle, "PREVIOUS", digest):
            fn = bundle.replay
            public, seal = fn(p, previous, self.key)
            self.assertEqual(public, summary)
            self.assertEqual(fn(p, previous, self.key, seal), (summary, seal))
            with self.assertRaises(ValueError):
                fn(p, previous, self.key, pin("other"))
            with patch.object(bundle, "PREVIOUS", pin("wrong clock")), self.assertRaises(ValueError):
                fn(p, previous, self.key)
            with self.assertRaises(ValueError):
                bundle.basis(previous, self.cfg, dict(self.meta, commit=old["commit"]))
            put(p, "summary", dict(summary, decision={}))
            with self.assertRaises(ValueError):
                fn(p, previous, self.key)

    def test_rank_binding(self):
        self.gather()
        x, y = self.rows[:2]
        for k, v in (("hardware", x["hardware"]), ("end_ns", END+1), ("end_ns", START+20),
                     ("result", self.rows[3]["result"]), ("rank", True),
                     ("result", x["result"]), ("branch", "encoder"), ("manifest", pin("other")),
                     ("hardware", dict(y["hardware"], torch="changed"))):
            put(self.p, "unit-1", dict(y, **{k: v}))
            with self.assertRaises(ValueError):
                self.gather()
        put(self.p, "unit-1", y)
        for rank in (0, 1):
            dirty = deepcopy(self.rows[rank])
            r = dirty["result"]
            stage = r["verification_memory"] if rank else r["windows"][0]["paths"]["cast"]
            stage["peak_reserved_bytes"] = 78 << 30
            put(self.p, f"unit-{rank}", dirty)
            with self.assertRaises(ValueError):
                self.gather()
            put(self.p, f"unit-{rank}", self.rows[rank])
        dirty = deepcopy(x)
        dirty["result"]["identity"]["rows"][0] = pin("different input")
        put(self.p, "unit-0", dirty)
        with self.assertRaises(ValueError):
            self.gather()
