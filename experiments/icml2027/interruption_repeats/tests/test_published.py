"""Verify every published bin against its effect and reconcile the parent."""

import json
from math import fsum, isclose
from pathlib import Path

from interruption_repeats import parent, report, validate
from vote_state import stamp, wire

HERE = Path(__file__).resolve().parents[1]


def test_publication():
    data = (HERE/"result.json").read_bytes()
    assert stamp(HERE/"result.json") == "559b463e23d2826153f2d99f0688133f938481bbdaeba15beac83a0af9437de2"
    p = parent()
    assert not p["comparison"]["decisions"]["distance"]
    packet = validate(json.loads(data))
    assert wire(packet) == data
    s = packet["summary"]
    assert report.render(s) == (HERE/"TABLES.md").read_text()
    for part, total in zip((s, *s["splits"]), (61440, 30720, 30720), strict=True):
        assert sum(part["counts"]) == total
        for effect in part["effects"].values():
            contrib = []
            for n, cell in zip(part["counts"], effect["bins"], strict=True):
                x = cell["mean"]*n/total if n else 0.
                assert isclose(x, cell["contribution"], abs_tol=1.e-14)
                contrib.append(x)
            assert isclose(fsum(contrib), effect["mean"], abs_tol=1.e-14)
            left = part["retained"]
            right = effect["remaining_by_domain"]
            assert isclose(fsum(n*right[k] for k, n in left.items() if n)/sum(left.values()),
                           effect["remaining"], abs_tol=1.e-14)
