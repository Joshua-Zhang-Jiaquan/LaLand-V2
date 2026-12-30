import pytest
from phrase_results.report import load, verify


@pytest.mark.parametrize(
    "test", ("gains", "slots", "work", "eligibility", "old", "unsupported", "conditional")
)
def test_changes(test):
    d = load()
    r = d["results"]
    if test == "gains":
        r["primary"]["gains"] -= 1
    if test == "slots":
        r["work"]["crowded"]["P0R0"]["posting_slots"] += 1
    if test == "work":
        r["work"]["neutral"]["P1R1"]["verification_pairs"] -= 81
    if test == "eligibility":
        d["source"]["eligible_for_nomination"] = True
    if test == "old":
        r["counts"]["rival"]["short"]["P0R0"]["reply_first"] += 1
    if test == "unsupported":
        r["counts"]["missing"]["crowded"]["P1R1"]["unsupported_accepted"] += 1
    if test == "conditional":
        r["counts"]["revision"]["neutral"]["P1R1"]["exact_given_accept"] = 0.0
    with pytest.raises(ValueError):
        verify(d)
