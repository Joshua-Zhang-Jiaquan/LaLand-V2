"""Public arithmetic checks use the first authenticated archive and synthetic paired changes."""

import json
from xml.etree import ElementTree

import pytest

from read_cost_131 import report


def example():
    source = json.loads((report.HERE / "evidence" / "step-10882.json").read_text())
    return source["results"][0]["scores"]


def test_early_scores():
    report.reconcile(example())


@pytest.mark.parametrize(
    "fault", ["rev", "domain", "sign", "mass", "length", "first", "infinite"]
)
def test_corrupted_comparison(fault):
    q = example()
    if fault == "rev":
        for field in ("en", "math"):
            q["full"]["regret"]["by_domain"][field] *= -1
        q["full"]["regret"]["mean"] *= -1
    if fault == "domain":
        q["short_one"]["identity"]["by_domain"]["math"] += 0.1
    if fault == "sign":
        q["short_two"]["length"]["negative"] = -1
    if fault == "mass":
        q["full"]["shorten_at_one"]["ties"] += 1
    if fault == "infinite":
        q["long_two"]["index_gain"]["ci95"][1] = float("inf")
    if fault == "length":
        q["full"]["long_one"] = q["full"]["short_one"]
    if fault == "first":
        q["long_one"]["length"] = q["long_two"]["length"]
    with pytest.raises(ValueError):
        report.reconcile(q)


def test_directions():
    q = example()
    pairs = {
        f"{a}_over_{b}": {"total": {"median": 1.1, "minimum": 0.9, "maximum": 1.2}}
        for a, b, _, _ in report.COMPARISONS
    }
    s = report.chart([None, q, None], {"cpu": {"pairs": pairs}})
    tree = ElementTree.fromstring(s)
    assert len(tree.findall("{*}circle")) == 10
    assert s.count("1.1000×") == 5
    assert f"{-q['full']['regret']['mean']:+.5f}" in s
