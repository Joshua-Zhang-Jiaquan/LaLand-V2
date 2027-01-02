"""Generated CPU checks with no native reader, tokenizers, NumPy or Torch imports."""

from array import array
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from hashlib import sha256
from io import StringIO
import json
from math import fsum
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from endpoint_correction import AUDIT, WIDTHS, discrepancy, fingerprint, need
from single_terms import anchors, capture as c
from single_terms.source import DOMAINS, KEYS, Panel, _joined, _means

ORDINARY = "3d4b1b6d19065e17aa1d9c094b9414058d8485aeb26c3adfbe670b98f30743c0"
COMMON = tuple(k for k in KEYS if k[1] < 4)


def _reference():
    sources, one, dual = [], [], []
    header = {"generated": True}
    for i, (domain, j) in enumerate(KEYS):
        source = dict(domain=domain, id=j, short=dict(nll=1.0), long=dict(nll=2.0))
        a = {w: dict(one=i + x, one_no_pointer=99.0)
             for w, x in zip(WIDTHS, (1.0, 2.0), strict=True)}
        one.append(dict(tag=fingerprint([header, source, i]), audit=i in AUDIT, scores=a))
        dual.append(dict(scores={w: dict(neither=2 * a[w]["one"], live=3.0) for w in WIDTHS}))
        sources.append(source)
    live = [{w: dict(live=r["scores"][w]["one"]) for w in WIDTHS} for r in one]

    def level(n):
        return dict(mean=127.5 + n, by_domain={d: 31.5 + 64 * i + n for i, d in enumerate(DOMAINS)})

    first, second = {}, {}
    for i, w in enumerate(WIDTHS):
        x = level(i + 1)
        first[w] = dict(levels=dict(one=x))
        second[w] = dict(neither=dict(mean=x["mean"] * 2,
                                      by_domain={k: v * 2 for k, v in x["by_domain"].items()}))
    prior = dict(header=header, drift=discrepancy(live, sources),
                 estimates=dict(heads=dict(native=first)))
    return one, dual, sources, prior, dict(summary=dict(losses=second))


class Identity(unittest.TestCase):
    def test_pinned_arms(self):
        for arm in ("F1", "F2"):
            a, b, ident = anchors(arm, ORDINARY)
            self.assertEqual(a["other_receipt"], b["receipt"])
            self.assertEqual(ident["checkpoint"], b["header"]["checkpoint"])
        for arm, receipt in (("H1", ORDINARY), ("F1", a["receipt"]), ("F2", "0" * 64)):
            with self.assertRaises(ValueError):
                anchors(arm, receipt)

    def test_mean_cell_and_alignment(self):
        args = _reference()
        r = _means(*args)
        self.assertEqual(r["F1"], tuple(i + 1.0 for i in range(256)))
        self.assertEqual(r["F2"], tuple(i * 2 for i in r["F1"]))
        args[1][180]["scores"]["short"]["neither"] += 1.0
        with self.assertRaises(ValueError):
            _means(*args)
        args = _reference()
        args[0][2], args[0][3] = args[0][3], args[0][2]
        with self.assertRaises(ValueError):
            _means(*args)

    def test_full_text_and_tail_bytes(self):
        first = memoryview(array("I", range(16384)))
        docs = [first] * 256
        sources = [dict(domain=d, id=i, span=16384, tokens=256,
                        source=sha256(first).hexdigest(), suffix=sha256(first[-256:]).hexdigest())
                   for d, i in KEYS]
        verified = _joined(docs, KEYS, COMMON, docs, sources)
        self.assertEqual(verified[0][2], sha256(first[-4096:]).hexdigest())
        other = docs.copy()
        other[-1] = memoryview(array("I", [0] * 256 + list(range(256, 16384))))
        for keys, common, raw in ((KEYS, COMMON, other), (KEYS[::-1], COMMON, docs),
                                  (KEYS, COMMON[:-1], docs), (KEYS, KEYS[:16], docs)):
            with self.assertRaises(ValueError):
                _joined(docs, keys, common, raw, sources)
        sources[-1]["suffix"] = sources[-1]["source"]
        with self.assertRaises(ValueError):
            _joined(docs, KEYS, COMMON, docs, sources)

    def test_tile_order_and_query_count(self):
        seq = list(range(4096))
        row = {"nll": 1.0}

        def tile(x):
            return SimpleNamespace(shape=(len(x),), tolist=lambda: list(x))

        cuts = [(tile(seq[j:j + 64]), tile([1.0] * 64)) for j in range(3840, 4096, 64)]
        call = [(1, 8, 32)]
        self.assertEqual(c._observed(seq, row, call, cuts), dict(native=[1.0] * 256, mean=1.0))
        for calls, rows in (([], cuts), (call * 2, cuts), (call, cuts[:-1]), (call, cuts[::-1])):
            with self.assertRaises(ValueError):
                c._observed(seq, row, calls, rows)


class TinyDocs:
    def __getitem__(self, index):
        i, crop = index
        if crop != slice(-4096, None):
            raise AssertionError("wrong slice")
        return array("I", [i] * 4096)


def mean(v):
    return fsum(v) / 256


def emit(path, obj):
    with path.open("x") as f:
        os.fchmod(f.fileno(), 0o600)
        f.write(json.dumps(obj, sort_keys=True, allow_nan=False) + "\n")


class Restart(unittest.TestCase):
    def setUp(self):
        # The real private binder imports only data.check from the H/L module.
        self.enterContext(patch.dict(sys.modules, {"data": SimpleNamespace(check=need)}))
        temp = self.enterContext(TemporaryDirectory(dir=Path(__file__).resolve().parent))
        self.path = Path(temp) / "one"
        self.panel = Panel(dict(arm="F1"), TinyDocs(), None, COMMON,
                           tuple(map(str, range(256))), tuple(i + 1.0 for i in range(256)))
        self.log, self.calls, self.loads = StringIO(), [], 0

    def load(self):
        self.loads += 1
        return "generated"

    def advance(self, stop, pin=None, write=emit):
        def observe(net, seq):
            self.assertEqual((net, len(seq)), ("generated", 4096))
            i = seq[0]
            if i == stop:
                raise InterruptedError
            self.calls.append(i)
            return dict(mean=i + 1.0, native=[i + 1.0] * 256)

        with redirect_stderr(self.log):
            return c._continue(self.path, self.panel, pin, mean, write, self.load, observe)

    def interrupt(self, stop, *args):
        with self.assertRaises(InterruptedError):
            self.advance(stop, *args)
        return self.log.getvalue().splitlines()[-1].split("receipt=")[1]

    def test_multiple_interruptions_and_replay(self):
        a = self.interrupt(0)
        b = self.interrupt(128, a)
        with self.assertRaises(ValueError):
            self.advance(130, a)
        with self.assertRaises(ValueError):
            c._recover(self.path, self.panel, b, mean, complete=True)
        last = self.interrupt(255, b)
        pin = self.advance(None, last)
        self.assertEqual(self.advance(None, pin), pin)
        self.assertEqual(self.calls, list(range(256)))
        self.assertEqual(self.loads, 4)
        check = sha256()
        for name in c.FILES:
            old = (self.path / name).read_bytes()
            check.update(f"{sha256(old).hexdigest()}  {name}\n".encode())
        self.assertEqual(check.hexdigest(), pin)
        rows, _ = c._recover(self.path, self.panel, pin, mean, complete=True)
        self.assertEqual(len(rows), 256)
        self.assertEqual(rows[255]["native"], [256.0] * 256)

    def test_between_link_and_readback(self):
        def stop(path, obj):
            emit(path, obj)
            raise InterruptedError

        pending = self.interrupt(None, None, stop)
        self.assertTrue(self.log.getvalue().startswith("0 prepared receipt="))
        self.interrupt(1, pending)
        self.assertEqual(self.calls, [0])

    def test_cross_arm_and_mutation(self):
        pin = self.interrupt(3)
        original = self.panel
        self.panel = replace(original, header=dict(arm="F2"))
        with self.assertRaises(ValueError):
            self.advance(6, pin)
        self.panel = original
        path = self.path / "doc-001.json"
        before = path.read_bytes()
        path.write_bytes(before.replace(b"2.0", b"2.5", 1))
        with self.assertRaises(ValueError):
            self.advance(6, pin)
        path.write_bytes(before)
        path.chmod(0o640)
        with self.assertRaises(ValueError):
            self.advance(6, pin)
        path.chmod(0o600)
        path.unlink()
        path.symlink_to(self.path / "doc-002.json")
        with self.assertRaises(ValueError):
            self.advance(6, pin)
        self.assertEqual(self.loads, 1)

    def test_precision_and_control_means(self):
        row = dict(key="0", native=[1.0] * 256, mean=1.0)
        c._validate(self.panel, 0, row, mean)
        for bad in (dict(key="1"), dict(mean=1.25, native=[1.25] * 256),
                    dict(native=[True] * 256), dict(native=[1.0] * 255),
                    dict(native=[1.0 + 1e-10, 1.0 - 1e-10] + [1.0] * 254),
                    dict(native=[float("nan")] * 256), dict(native=[2.0] * 256)):
            with self.assertRaises(ValueError):
                c._validate(self.panel, 0, dict(row, **bad), mean)

    def test_no_capture_in_replay(self):
        argv = ["--arm", "F1", "--ordinary-receipt", ORDINARY, "--replay"]
        for name in ("root", "pilot", "endpoint", "one", "ordinary", "shared", "primary", "base", "private"):
            argv.extend(["--" + name, "dummy"])
        with (patch.object(c, "capture", side_effect=AssertionError),
              patch.object(c, "replay") as replay, redirect_stderr(StringIO()),
              redirect_stdout(StringIO()) as out):
            with self.assertRaises(SystemExit):
                c.main(argv)
            replay.assert_not_called()
            c.main(argv + ["--receipt", "b" * 64])
            replay.assert_called_once()
            self.assertEqual(out.getvalue().strip(), "b" * 64)
