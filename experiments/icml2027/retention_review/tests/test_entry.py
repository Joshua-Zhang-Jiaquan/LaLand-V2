"""Verify the case-free launch rehearsal against the two frozen source releases."""

from pathlib import Path

from phase_c_intake import evidence, prelude
from retention_review import balance, entry


def test_public_startup_inventory():
    checked = balance.verified(balance.REPORTS / "optimizer-17.json", balance.REHEARSAL)
    packet = balance.verified(
        balance.REPORTS / "restart-17.json",
        "42f54f0b8d30283b4160a5c8733e53e188283cd6bd29219820b69d629eb063f9",
    )
    assert packet["historical"] == balance.REHEARSAL
    assert packet["prelude"] == prelude.sha(evidence.PRELUDE)
    assert packet["implementation"] == prelude.sha(Path(entry.__file__).resolve())
    assert packet["step"] == 512 and packet["stage"] == "screen"
    assert packet["split"] == "development" and packet["count"] == 17
    assert packet["authorized"] is packet["launched"] is False
    assert packet["input_releases"] == 112
    assert len(packet["checked"]) == 17
    assert packet["checked"].keys() == checked["checked"].keys()
    assert len({r["release"] for r in packet["checked"].values()}) == 2
    assert sum(r["teacher"] for r in packet["checked"].values()) == 2
    for name, record in packet["checked"].items():
        source = checked["checked"][name]
        published = balance.verified(
            balance.REPORTS.parent / "screens" / (name + ".json"), source["report"]
        )
        assert record["checkpoint"] == published["checkpoint"] == source["checkpoint"]
        assert record["receipt"] == source["receipt"]
        assert record["release"] == published["receipt"]["release"]
        assert record["teacher"] == bool(published["teacher_params"])
