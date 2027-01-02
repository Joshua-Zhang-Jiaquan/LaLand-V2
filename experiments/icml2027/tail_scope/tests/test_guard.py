from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from paired_tails import Tail
from tail_scope import Entry
from tail_scope.guard import Source, pin, read_region, status_key, unique


class Bounds(TestCase):
    def test_inputs(self):
        self.assertEqual(pin()["targets"],10240)
        unique({"x":list(range(40))})
        with self.assertRaises(ValueError):
            unique({"x":[2]*40})

    def test_bounds_and_change(self):
        with TemporaryDirectory() as tmp:
            p=Path(tmp).resolve()/"tokens.u32"
            p.write_bytes(bytes(range(40)))
            st=status_key(p.lstat())
            self.assertEqual(read_region(p, st, 1, 5), bytes(range(4,24)))
            for start,n in [(False,1),(8,3),(-1,1),(0,0)]:
                with self.assertRaises(ValueError):
                    read_region(p,st,start,n)
            p.write_bytes(bytes(range(44)))
            with self.assertRaises(ValueError):
                read_region(p,st,1,1)

    def test_earlier_prefix(self):
        with TemporaryDirectory() as tmp:
            unit=Path(tmp).resolve()/"tokens.u32"
            folder=unit.parent/"row"
            folder.mkdir()
            row=folder/unit.name
            x=bytes(range(4))*307200
            a=b"0"*12
            unit.write_bytes(a+x+b"tail")
            row.write_bytes(b"p"*16+x[:16])
            h=lambda raw:sha256(raw).hexdigest()
            t=Tail("math_public",2,3,4,307200)
            e=Entry(t,unit,h(x),"f"*64,"d"*64,h(row.read_bytes()),0,4)
            self.assertEqual(Source(e,status_key(unit.lstat()),row,status_key(row.lstat()),8).load(),x)
            row.write_bytes(b"p"*32)
            with self.assertRaises(ValueError):
                Source(e,status_key(unit.lstat()),row,status_key(row.lstat()),8).load()
