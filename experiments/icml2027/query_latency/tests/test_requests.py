"""Small NumPy readers. No model library, compiler, real tokens or saved inputs."""

from contextlib import nullcontext, redirect_stderr
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from io import StringIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from adaptive_greedy.tests.test_greedy import Toy
from backoff_state import EMPTY, lookup
from distant_sums import custody
from ordinary_terms import archive
from suffix_cache import oracle
from query_latency import NEURAL, PROMPT, STEPS, header, schedule, wire
from query_latency.meter import expected
from query_latency.request import _feed, audit, control, run_block
from query_latency.receipt import append, prefix


class Projection:
    def forward(self, input):
        return input


class Read:
    def __init__(self, n):
        self.n = n
        self.query = Projection()

    def forward(self, plan, offset, teacher, rounds):
        count = rounds if rounds else self.n
        for _ in range(count):
            self.query.forward(plan)
        return count


class Net:
    cfg = SimpleNamespace(location="local", max_seq=16384)

    def __init__(self, n=2):
        self.refiner = Read(n)

    def commit(self, ids, diagnostics=None):
        self.prepare(ids.reshape(1, -1, 32), False, True, diagnostics, seeds=42)

    def prepare(self, blocks, training_labels, commit_only, diagnostics=None, **kwargs):
        if not commit_only:
            return self.refiner.forward(blocks[..., None], kwargs["offset"], None,
                                        (diagnostics or {}).get("rounds"))


class Cursor(Toy):
    def __init__(self):
        super().__init__()
        self.net = Net()
        self.y = np.zeros((1, 1, 32), np.int64)

    def _get(self):
        return self

    def prefill(self, ids):
        values = list(ids)
        self.net.commit(np.asarray(values))
        super().prefill(values)

    def emit(self):
        if self.position % 32 == 0:
            self.n = self.net.prepare(self.y, False, False, seeds=42, read_only=True,
                                      offset=self.position//32)
        e = super().emit()
        e.logits[0] += self.n
        return e

    def append(self, token):
        if self.position % 32 == 31:
            self.net.prepare(self.y, False, True, seeds=42)
        super().append(token)


class Index:
    """Generated stand-in for the separate native integration fixture."""
    def __init__(self, prefix):
        self.capacity = len(prefix) + 256
        self.array_bytes = 16*self.capacity
        self.position = len(prefix)
        self.ids = np.empty(self.capacity, dtype="<u4")
        self.ids[:self.position] = prefix

    def lookup(self):
        x = self.ids[:self.position]
        rows = oracle._scan(x)
        return rows, EMPTY if rows else lookup.scan(x)

    def append(self, token):
        self.ids[self.position] = token
        self.position += 1

    def close(self):
        self.ids = None


def factory():
    return nullcontext(Cursor())


class Requests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc = np.random.default_rng(42).integers(0, 13, 16384, dtype="<u4")
        cls.doc[16124:16147] = cls.doc[900:923]
        cls.doc.flags.writeable = False
        cls.identity = next(schedule())
        cls.block = run_block(cls.identity, cls.doc, factory, factory,
                              SimpleNamespace(index=Index), None, single=Net(1))

    def test_preparation_and_independent_controls(self):
        self.assertIsNone(sys.getprofile())
        self.assertLessEqual(audit(self.block, self.identity, self.doc), 1e-10)
        controls = self.block["controls"]
        self.assertNotEqual(controls["1"]["emissions"], controls["2"]["emissions"])
        for key, x in controls.items():
            for v in x["calls"].values():
                self.assertEqual(v, expected(int(key)))
                self.assertEqual([r[-1] for r in v], [0, int(key), 0, int(key)])

    def test_reject_stale_or_fabricated_traces(self):
        for change in (
            lambda b: b.update(stream="0"*64),
            lambda b: b["controls"]["1"]["calls"]["prepared"][0].__setitem__(4, 1),
            lambda b: b["controls"]["2"]["calls"]["control"][3].__setitem__(4, 1),
            lambda b: b["runs"].reverse(),
            lambda b: b["runs"][0]["serial"][2].__setitem__(1, 1.55),
            lambda b: b["runs"][2]["serial"][0].__setitem__(2, 99),
            lambda b: b["runs"][0].update(hits=True),
            lambda b: b["runs"][0].update(index_bytes=262144),
            lambda b: b["runs"][2]["wall"].__setitem__(1, 0),
        ):
            v = deepcopy(self.block)
            change(v)
            with self.assertRaises(ValueError):
                audit(v, self.identity, self.doc)

    def test_bitwise_emission_and_error_cleanup(self):
        e = Cursor()
        e.prefill(range(NEURAL))
        a = e.emit()
        a.logits[1] = 0.
        for field in ("pointer", "logits", "log_keep", "ids", "valid"):
            b = deepcopy(a)
            if field == "logits":
                b.logits[1] = -0.
            elif field == "pointer":
                b = replace(b, pointer=(*b.pointer[:-1], -np.inf))
            elif field == "log_keep":
                b = replace(b, log_keep=b.log_keep+1e-15)
            elif field == "ids":
                b = replace(b, ids=b.ids[::-1])
            else:
                b = replace(b, valid=b.valid[::-1])
            with self.assertRaises(ValueError):
                _feed(sha256(), a, b)
        # Treating an intact control as single must fail and both scopes must close.
        trial = Cursor()
        net = trial.net
        with self.assertRaises(ValueError):
            control(Cursor(), lambda: nullcontext(trial), 1,
                    self.doc[:PROMPT], self.doc[PROMPT:PROMPT+STEPS])
        self.assertIsNone(sys.getprofile())
        self.assertIs(trial.net, net)

    def test_wrong_query_count_even_when_predictions_match(self):
        # The control emits the right logits but secretly performs extra query work.
        class Extra(Read):
            def forward(self, plan, offset, teacher, rounds):
                n = super().forward(plan, offset, teacher, rounds)
                self.query.forward(plan)
                return n

        raw = Cursor()
        raw.net.refiner = Extra(2)
        with self.assertRaisesRegex(ValueError, "wrong block query counts"):
            control(raw, factory, 2, self.doc[:PROMPT], self.doc[PROMPT:PROMPT+STEPS])
        self.assertIsNone(sys.getprofile())

    def test_receipt_requires_exact_external_commitment(self):
        h = header()
        with TemporaryDirectory() as tmp, redirect_stderr(StringIO()):
            folder = Path(tmp).resolve()/"blocks"
            with archive.lease(folder, None, writing=True):
                chain = sha256()
                append(folder, chain, 0, h, custody.emit)
                start = chain.hexdigest()
            with archive.lease(folder, start, writing=True):
                blocks, chain = prefix(folder, h, start, complete=False)
                self.assertEqual(blocks, [])
                append(folder, chain, 1, self.block, custody.emit)
            receipt = chain.hexdigest()
            with archive.lease(folder, receipt, writing=False):
                blocks, _ = prefix(folder, h, receipt, complete=False)
                self.assertEqual(wire(blocks), wire([self.block]))
                for obj, key, complete in ((h, start, False), (h, receipt, True),
                                           (dict(h, cpu_bf16=False), receipt, False)):
                    with self.assertRaises(ValueError):
                        prefix(folder, obj, key, complete=complete)
                audit(blocks[0], self.identity, self.doc)
            # Finish an invented archive using the ordinary append/readback contract.
            with archive.lease(folder, receipt, writing=True):
                for i in range(2, 17):
                    append(folder, chain, i, dict(generated=i), custody.emit)
            with archive.lease(folder, chain.hexdigest(), writing=False):
                full, recovered = prefix(folder, h, chain.hexdigest(), complete=True)
                self.assertEqual(len(full), 16)
                self.assertEqual(recovered.hexdigest(), chain.hexdigest())
            (folder/"query-15.json").write_text('{"generated": 17}\n')
            with archive.lease(folder, chain.hexdigest(), writing=False):
                with self.assertRaises(ValueError):
                    prefix(folder, h, chain.hexdigest(), complete=True)
