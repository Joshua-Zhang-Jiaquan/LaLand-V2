"""A full synthetic four-attempt replay, pressure boundaries and closure checks."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from generated_device import allocation as first
from generated_device.tests import test_allocation as inventory
from generated_device.tests.test_verify_result import pin
from stable_device import allocation as repeated, bundle as stable, checks
from stable_device.tests import test_chain as fixtures
from stable_device.tests.test_evidence import policy
from sustained_protocol.tests.test_chain import put
from unit_summary.tests.test_summary import decoder, vocab
from vocab_unit.tests.test_validate import sample
from unit_device import allocation, bundle, entry

START = 10**18
END = START + 34*10**9
HARDWARE = dict(capacity=80 << 30, model="NVIDIA H100 80GB HBM3", torch="test")


def narrow(timing):
    # The synthetic throughput fixture has 2,000 seconds available. Leave
    # 50 seconds for setup and expand every step to 16 seconds (131,072/s).
    timing = deepcopy(timing)
    for i, row in enumerate(timing["updates"], 1):
        row.update(seconds=16., throughput=131072., elapsed_ns=i*16_250_000_000)
        for member in row["workers"]:
            member["seconds"] = 15.3 + member["rank"]/10
    return timing


def cards(path, ticket, prior):
    rows = []
    for i, branch in enumerate(entry.spec()["branches"]):
        hw = dict(device=pin(i), model=prior["allocation"]["model"],
                  capacity=prior["allocation"]["capacity"], torch=prior["torch"],
                  flags=prior["stability"])
        row = dict(manifest=ticket, rank=i, branch=branch, hardware=hw,
                   start_ns=START+1, end_ns=END-1, result=vocab() if i % 2 else decoder())
        put(path, f"unit-{i}", row)
        rows.append(row)
    return rows


class Component(TestCase):
    def test_replay_four_folders(self):
        chain = fixtures.Chain()
        chain.setUp()
        self.addCleanup(chain.doCleanups)
        chain.install(True, chain.complete())
        timing = narrow(chain.timing)
        key = chain.ticket[True]
        put(chain.c, "entered", dict(manifest=key, started_ns=START-100))
        for k, row in zip(stable.timed.EVENTS, timing["updates"], strict=True):
            put(chain.c, k, dict(manifest=key, event="update", **row))
        report = put(chain.c, "report", timing)
        put(chain.c, "summary", checks.validate_timing(timing, chain.first))
        put(chain.c, "exit", dict(manifest=key, entered_ns=START-100,
                                  ended_ns=START + 2001*10**9, status=0))
        (chain.c/"worker.log").touch(mode=0o600)
        _, digest = stable.replay_timing(chain.c, chain.b, key)
        old = chain.meta[True]
        root = entry.root_for(chain.pilot)
        work = root/"ledger"/entry.RID/"001"
        work.mkdir(mode=0o700, parents=True)
        prior = dict(ticket=key, closure=pin("clock"), receipt=digest, report=report)
        cfg = put(work, "spec", entry.spec())
        review = dict(chain.review[True], version="units-d2-v1", trial=cfg,
                      prior=prior, release=pin("new release"))
        meta = dict(old, review=put(work, "review", review), release=review["release"],
                    spec=cfg, commit=pin("new commit"), name=entry.RID+"/001")
        ticket = put(work, "manifest", meta)
        put(work, "entered", dict(manifest=ticket, started_ns=START))
        (work/"worker.log").touch(mode=0o600)
        cards(work, ticket, timing)
        report, summary = bundle.gather(work, ticket, timing, START, END)
        put(work, "summary", summary)
        put(work, "report", report)
        put(work, "exit", dict(manifest=ticket, entered_ns=START, ended_ns=END, status=0))
        with patch.multiple(entry, TICKET=key, PREVIOUS=(old["commit"], old["release"])):
            public, seal = bundle.replay(work, chain.c, ticket)
            self.assertEqual(public, summary)
            self.assertEqual(bundle.replay(work, chain.c, ticket, seal), (summary, seal))
            with self.assertRaises(ValueError):
                bundle.replay(work, chain.c, ticket, pin("another seal"))
            put(work, "report", dict(report, manifest=pin("different ticket")))
            with self.assertRaises(ValueError):
                bundle.replay(work, chain.c, ticket)

    def test_gate(self):
        row = dict(usable_for_feasibility=True, approved=False, synthetic=True, credit_hours=0,
                   rates=dict(synchronized=dict(ci95=[1, 131557.9])))
        bundle.shortfall(row)
        with self.assertRaises(ValueError):
            bundle.shortfall(dict(row, usable_for_feasibility=False))
        for hi in (True, 0, 131558, float("nan"), float("inf")):
            row["rates"]["synchronized"]["ci95"][1] = hi
            with self.assertRaises(ValueError):
                bundle.shortfall(row)

    def test_rank_timing_and_identity(self):
        with TemporaryDirectory() as d:
            p = Path(d)
            prior = dict(torch="test", allocation=HARDWARE, stability=policy())
            key = pin("test")
            rows = cards(p, key, prior)
            def check():
                return bundle.gather(p, key, prior, START, END)
            check()
            for k, v in (("hardware", rows[0]["hardware"]), ("branch", "decoder"),
                         ("rank", True), ("manifest", pin("another")), ("end_ns", END+1),
                         ("result", sample(True))):
                put(p, "unit-1", dict(rows[1], **{k: v}))
                with self.assertRaises(ValueError):
                    check()
            put(p, "unit-1", rows[1])
            for k, v in (("model", "other"), ("torch", "old"), ("capacity", 79 << 30),
                         ("flags", dict(policy(), tf32=True))):
                device = dict(rows[2]["hardware"], **{k: v})
                put(p, "unit-2", dict(rows[2], hardware=device))
                with self.assertRaises(ValueError):
                    check()
            put(p, "unit-2", rows[2])
            bad = deepcopy(rows[0])
            bad["result"]["verification_memory"]["peak_reserved_bytes"] = 78 << 30
            put(p, "unit-0", bad)
            with self.assertRaises(ValueError):
                check()

    def test_settlement(self):
        i = inventory.PostTraining()
        i.setUp()
        for k, j, t in ((first.SLOT, "one", 397), (repeated.SLOT, "two", 541),
                        (repeated.SPEED, "three", 3456)):
            i.rows[k] = dict(id=j, status="job_succeeded", hours=round(8*t/3600, 5))
        params = dict(i.params, prior="one", recheck="two", timing="three", ticks=3456000)
        self.assertEqual(allocation.scope(i.raw, **params)["with_proposal"], 40)
        for k, v in (("timing","one"), ("ticks", 3456009), ("ticks", 7200001), ("ticks", False)):
            with self.assertRaises(ValueError):
                allocation.scope(i.raw, **dict(params, **{k: v}))
        i.rows[repeated.SPEED]["status"] = "job_running"
        with self.assertRaises(ValueError):
            allocation.scope(i.raw, **params)

    def test_environment_and_holds(self):
        with TemporaryDirectory() as d:
            p = Path(d)
            pilot = p/"pilot"
            (p/"hl-next16").mkdir()
            (p/"hl-next16/hold").touch()
            root = entry.root_for(pilot)
            root.mkdir(parents=True)
            entry.live(pilot)
            (root/"pause").symlink_to("absent")
            with self.assertRaises(ValueError):
                entry.live(pilot)
            with patch.dict("os.environ", TORCH_ALLOW_TF32_CUBLAS_OVERRIDE="1"):
                env = entry.strict.environment(p)
                self.assertNotIn("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", env)
                self.assertEqual(env["CUBLAS_WORKSPACE_CONFIG"], ":4096:8")
        self.assertEqual(entry.raw(Path(entry.__file__).with_name("DESIGN.md")), entry.DESIGN)
        self.assertEqual(entry.spec()["credit_hours"], 0)
        self.assertEqual(entry.spec()["minutes"], 30)
        self.assertFalse(entry.spec()["approved"])
        for group in ("decoder", "vocabulary"):
            name = "decoder_unit" if group == "decoder" else "vocab_unit"
            self.assertEqual(entry.raw(Path(entry.__file__).parents[1]/name/"DESIGN.md"),
                             entry.spec()[group])
