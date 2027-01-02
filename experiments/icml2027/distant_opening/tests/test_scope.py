"""Generated-only linkage and negative tests, without a model."""
import os
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import numpy as np

from distant_opening import ARCHIVE, PROTOCOL, approvals, implementation, pins
from distant_opening import run as r
from ordinary_terms import archive
from restart_audit import digest, file_hash


def header():
    return dict(protocol=PROTOCOL,source=implementation(),arm="F2",step=11778,positions=10**10,
                count=40,crop=3840,reader="a"*64,targets=256,seed=42,inputs="1"*64,
                checkpoint="2"*64,precision="cpu-bf16-autocast-no-cache",qualification="0"*64)


def example(n):
    return (bytes([n,0,0,0])*4096,bytes([n,0,0,0])*266240,bytes([n+1,0,0,0])*256)


def stream(_):
    for k in range(20):
        yield "math" if k else "zh",example(2*k),example(2*k+1)


class TestOpening(TestCase):
    def test_pins(self):
        h=header()
        p=pins(h,"f"*64)
        self.assertEqual(p["protocol"],PROTOCOL)
        self.assertEqual(p["source"],implementation())
        with self.assertRaises(ValueError):
            pins(h,"unknown")

    def test_scope_and_order(self):
        h=header()
        key,seq=r.question(h,1,example(2))
        self.assertEqual(seq,[2]*3840+[3]*256)
        self.assertNotEqual(key,r.question(h,0,example(2))[0])
        self.assertNotEqual(key,r.question(h,1,example(1))[0])
        with self.assertRaises(ValueError):
            r.question(h,40,example(2))
        with self.assertRaises(ValueError):
            r.tokens((248070).to_bytes(4,"little"))

    def test_two_independent_receipts(self):
        with TemporaryDirectory() as tmp, mock.patch(
            "tail_scope.qualify.require_approval",return_value={"passed":True}
        ):
            folder=Path(tmp).resolve()
            a,b=folder/"a",folder/"b"
            for p in (a,b):
                p.write_text(json.dumps(dict(passed=True)))
                p.chmod(0o600)
            receipt=file_hash(a)
            self.assertEqual(approvals(a,b,receipt),{"passed":True})
            with self.assertRaises(ValueError):
                approvals(a,a,receipt)
            b.chmod(0o644)
            with self.assertRaises(ValueError):
                approvals(a,b,receipt)
            b.write_text("{}")
            b.chmod(0o600)
            with self.assertRaises(ValueError):
                approvals(a,b,receipt)

    def test_archive_uses_forty(self):
        h=header()
        with TemporaryDirectory() as tmp:
            folder=Path(tmp).resolve()
            chain=sha256()
            for i,n in enumerate(ARCHIVE):
                raw=archive._encode(h if i==0 else {"key":digest(i)})
                (folder/n).write_bytes(raw)
                os.chmod(folder/n,0o600)
                archive._extend(chain,n,raw)
            data,_=r.prefix(folder,h,chain.hexdigest(),complete=True)
            self.assertEqual(len(data),40)
            (folder/ARCHIVE[-1]).unlink()
            with self.assertRaises(ValueError):
                r.prefix(folder,h,chain.hexdigest(),complete=True)

    @mock.patch.object(r,"inputs",stream)
    def test_bind_before_scoring(self):
        h=header()
        rows=[dict(key=r.question(h,i,example(i))[0],native=[2.]*256) for i in range(40)]
        def evaluate(o,d,c,t,n):
            self.assertEqual(abs(int(o[0])-int(d[0])),1)
            self.assertTrue(np.array_equal(c[-4:],o[-4:]))
            self.assertEqual(int(c[0])+1,int(t[0]))
            return dict.fromkeys(("native","recent","full","exchanged","remote","swapped","fixed"),
                                 n) | dict(length=np.zeros(256),hits=np.zeros(256))
        with mock.patch.object(r,"evaluate",evaluate),mock.patch.object(r.sys,"stderr"):
            result=r.analyze(None,h,rows,"e"*64)
            self.assertFalse(result["simultaneous"]["passed"])
            rows[0],rows[1]=rows[1],rows[0]
            with self.assertRaises(ValueError):
                r.analyze(None,h,rows,"e"*64)
