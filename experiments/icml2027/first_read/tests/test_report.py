"""Synthetic mapping and consistency with the separate intervention analysis."""

from copy import deepcopy
from unittest import TestCase

from endpoint_correction import stats as prior
from first_read import fingerprint, first_row, merge, report, stats


class TestMatch(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.one, cls.two = [], []
        for i in range(256):
            a = dict(domain=prior.DOMAINS[i//64], id=i%64)
            b = a.copy()
            for w, offset in (("short", .3), ("long", .4)):
                v = 1 + .01*(i%19) + offset
                z = v - (i%5)*offset*.001
                a[w] = dict(one=v+.01, one_no_pointer=v+.04)
                b[w] = dict(live=z, neither=v, bias_only=v-.001, state_only=z+.001,
                            live_no_pointer=z+.1, state_only_no_pointer=z+.1,
                            bias_only_no_pointer=v+.1, neither_no_pointer=v+.1)
            cls.one.append(a)
            cls.two.append(b)
        cls.joined = stats.compare(merge(cls.one, cls.two))
        cls.intervention = prior.summarize(cls.two)

    def test_partner(self):
        header = dict(checkpoint="a"*64, boundary="b"*64)
        for a, b in (("F1", "F2"), ("H1", "H2")):
            peer = dict(arm=b, checkpoint="c"*64, boundary="d"*64)
            report._partner(a, header, dict(header=peer))
            for field, change in (("arm", "F2" if b == "H2" else "H2"),
                                  ("checkpoint", header["checkpoint"]),
                                  ("boundary", header["boundary"])):
                with self.subTest(arm=a, field=field), self.assertRaises(ValueError):
                    report._partner(a, header, dict(header={**peer, field: change}))

    def test_join(self):
        report._check_estimates(self.joined, self.intervention)

    def test_changes(self):
        for group in ("decision", "domain", "simple", "paired"):
            d = deepcopy(self.joined)
            long = d["heads"]["native"]["long"]
            if group == "decision":
                d["primary"]["passes"] = not d["primary"]["passes"]
            elif group == "domain":
                d["primary"]["retained_percent"]["by_domain"]["math"] += .01
            elif group == "simple":
                long["levels"]["one"]["mean"] += .003
            else:
                long["contrasts"]["immediate"]["ci95"][0] -= .003
            with self.subTest(group=group), self.assertRaises(ValueError):
                report._check_estimates(d, self.intervention)

    def test_pair_order(self):
        with self.assertRaises(ValueError):
            merge(self.one, list(reversed(self.two)))

    def test_one_read_record(self):
        a = self.one[0]
        h = dict(header="synthetic")
        row = dict(tag=fingerprint([h, a, 0]), audit=True,
                   scores={k: dict(a[k]) for k in ("short", "long")})
        self.assertEqual(first_row(row, h, a, 0), a)
        with self.assertRaises(ValueError):
            first_row(row, h, a, 1)
        row["scores"]["short"]["one"] = 0.0
        with self.assertRaises(ValueError):
            first_row(row, h, a, 0)
