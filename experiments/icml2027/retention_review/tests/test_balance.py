import json
import pytest
from retention_review import balance as b, forecast as f


def test_adjusted_matches_direct_forecast():
    record = b.estimate()
    assert record == json.loads((b.REPORTS / "balance-23.json").read_bytes())
    inventory = b.verified(b.REPORTS / "retention-21.json", b.INVENTORY)
    catalog = {int(r["label"][:2]): r for r in inventory["tensor_bytes"]}
    closed = (*f.AFTER_21, 30, 32)
    assert record["completed_screens"] == 23 and record["approved"] is False
    for case, views in record["scenarios"].items():
        for view, observations in views.items():
            complete = closed if view == "reserve_repeat" else (*closed, 33)
            expected = f.estimate(
                catalog,
                complete,
                grid=inventory["additional_finalist_grid"],
                pins=inventory["fixed_pins"],
                writes=inventory["scheduled_writes"],
                finalists=int(case[0]),
                rolling=case.endswith("illustrative"),
            )
            assert observations["additional_screen_bytes"] == expected["remaining_screen_bytes"]
            for phase in ("through_confirmation", "all_phases"):
                row = observations[phase]
                assert all(row[k] == v for k, v in expected["byte_ranges"][phase].items())
                assert row["free_after_max"] + row["maximum"] == record["available_bytes"]
                assert row["missing_for_max"] == max(0, -row["free_after_max"])
            assert observations["through_confirmation"]["missing_for_max"] == 0
            assert observations["all_phases"]["missing_for_max"] > 0


def test_modified_sources_and_invalid_capacity(tmp_path):
    data = tmp_path / "other"
    data.write_bytes(b"{}")
    with pytest.raises(ValueError, match="aggregate"):
        b.verified(data, b.REHEARSAL)
    for v in (True, -1, 1.5):
        with pytest.raises(ValueError, match="capacity"):
            b.charges({}, {}, [], v)
    with pytest.raises(ValueError, match="unknown"):
        b.charges({}, {}, [3], 1)
