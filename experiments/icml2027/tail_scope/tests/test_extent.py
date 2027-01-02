from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from paired_tails import Host, Pair, Tail
from tail_scope import Entry, dimensions, extents, fixed, geometry


def parent(i, size=600000):
    return Tail("math_generated",i,40000*i,16384,size)


def pair(size=600000):
    return Pair(parent(1,size),parent(2,size),Host(11651,1,"math"),Host(11651,2,"math"))


def item(p,offset=0):
    t=Tail("math_generated",1,offset,16384,300000)
    return Entry(t,p,"f"*64,"e"*64,"c"*64,"b"*64,0,0)


class TestScope(TestCase):
    def test_registered_summary(self):
        self.assertEqual(fixed()["total"]["placed"],40)

    def test_boundaries(self):
        for n in (274432+16384,437011,600000,1048576):
            p=pair(n)
            for r in (p.first,p.second):
                a,b,c,d=geometry(r,p)
                self.assertGreaterEqual(a,r.take)
                self.assertEqual(c-b+1,266241)
                self.assertEqual(d-c,256)
                self.assertLess(d-a,524288)
        with self.assertRaises(ValueError):
            geometry(parent(4),pair())

    def test_duplicate_and_truncated(self):
        with TemporaryDirectory() as tmp:
            p=Path(tmp).resolve()/"tokens.u32"
            with p.open("xb") as f:
                f.truncate(4*600000)
            self.assertEqual(extents([item(p),item(p,300000)]),1)
            for offset in (299999,300001):
                with self.assertRaises(ValueError):
                    extents([item(p),item(p,offset)])
            q=p.parent/"alias"
            q.mkdir()
            alias=q/p.name
            alias.hardlink_to(p)
            with self.assertRaises(ValueError):
                extents([item(p),item(alias)])
            alias.unlink()
            alias.symlink_to(p)
            with self.assertRaises(ValueError):
                dimensions(alias)
            p.write_bytes(b"odd")
            with self.assertRaises(ValueError):
                dimensions(p)
