import pytest

from phrase_results import natural as n


@pytest.mark.parametrize("field", ("scope", "domains", "decision", "change", "work", "rate"))
def test_result_or_denom_drift(field):
    obj = n.load()
    assert n.verify(obj) is False
    r = obj["results"]
    long = r["lengths"]["16384"]
    if field == "scope":
        obj["source"]["language_model"] = True
    if field == "domains":
        long["domains"]["english"]["arms"]["P0R1"]["counts"]["key"] += 1
    if field == "decision":
        r["decision"]["replay_justified"] = True
    if field == "change":
        long["contrasts"]["P1R1"]["all"]["lexical"]["gains"] += 1
    if field == "work":
        obj["work"]["16384"]["P0R0"]["lexical_bytes"] += 1
    if field == "rate":
        long["overall"]["arms"]["P0R0"]["given_eligible"]["lexical"] = 0.5
    with pytest.raises(ValueError):
        n.verify(obj)
