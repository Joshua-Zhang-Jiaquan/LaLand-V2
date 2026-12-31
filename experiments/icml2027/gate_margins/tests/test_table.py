from copy import deepcopy
from unittest import TestCase
from gate_margins import DOMAINS, RETRIEVAL
from gate_margins.table import link, recompute, BASE, TICKET


def dummy(width):
    d = dict(
        reference=8834,
        reference_nll=1.0,
        limit=1.02,
        room=0.0,
        short=1.02,
        native16=1.0,
    )
    vals = {k: d.copy() for k in DOMAINS}
    for k in RETRIEVAL:
        vals[k].update(
            region_hit=14,
            region_room=0,
            net=2,
            net_room=0,
            removed=4,
            exact=6,
            candidate_hit=9,
            shortlist_hit=9,
            hit=8,
            min_gap=262145,
        )
    return dict(width=width, passed=True, domains=vals, failed=[])


def card():
    return dict(
        arm="F2",
        step=10882,
        seed=42,
        registration=TICKET,
        previous=BASE["F2"],
        chain="f" * 64,
        reports={"8834": "a" * 64, "10882": "b" * 64, "extra": "c" * 64},
        split="development",
        passed=True,
        primary=dummy(65536),
        extra=dummy(131072),
    )


def record():
    return {
        ("F2", 10882): dict(
            reported_gate=True, sidecars=dict(development="b" * 64, extra="c" * 64)
        )
    }


class TableTest(TestCase):
    def test_equal_threshold(self):
        link(card(), {}, record())

    def test_mismatch(self):
        for change in (
            lambda x: x.update(previous="2" * 64),
            lambda x: x.update(passed=False),
            lambda x: x.update(extra=None),
            lambda x: x["extra"]["domains"]["math"].update(short=1.1),
            lambda x: x["reports"].update(extra="e" * 64),
            lambda x: x["primary"]["domains"]["chinese"].update(exact=0),
        ):
            x = card()
            change(x)
            with self.assertRaises(ValueError):
                link(x, {}, record())

    def test_hold(self):
        for k in ("primary", "extra"):
            x = card()
            x[k]["domains"]["english"].update(exact=5, net=1, net_room=-1)
            x[k].update(failed=["english.net"], passed=False)
            x.update(passed=False)
            r = record()
            r["F2", 10882].update(reported_gate=False)
            if k == "primary":
                x.update(extra=None)
                del x["reports"]["extra"]
                del r["F2", 10882]["sidecars"]["extra"]
            link(x, {}, r)
            x[k]["failed"] = []
            with self.assertRaises(ValueError):
                link(x, {}, r)

    def test_references_and_distance(self):
        m = dummy(524288)
        refs = {8834: {k: 1.0 for k in DOMAINS}}
        self.assertTrue(recompute(m, 524288, refs))
        later = deepcopy(refs)
        later[10882] = {k: 0.95 for k in DOMAINS}
        with self.assertRaises(ValueError):
            recompute(m, 524288, later)
        m["domains"]["english"]["min_gap"] = 262144
        with self.assertRaises(ValueError):
            recompute(m, 524288, refs)
