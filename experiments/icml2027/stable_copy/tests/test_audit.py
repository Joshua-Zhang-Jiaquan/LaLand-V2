import pytest

from stable_copy import audit, LIMIT
from copy_state import dense


def fixture():
    return dict(
        binding=audit.protocol.registration(),
        eligible_audit=True,
        numerical={
            k: dict(
                eligible=True,
                maximum={p: LIMIT / 2 for p in ("dense", "target", "mutual")},
            )
            for k in ("all", "remainder", "prefix", "stopped")
        },
        results=dict(
            effects={
                "16K": {
                    "all": {
                        k: dict(ci95=[0.1, 0.2]) for k in ("C_minus_D", "A_minus_D")
                    }
                }
            }
        ),
    )


def test_disjoint_audits():
    assert dense.verify.__wrapped__.__globals__["one"] is dense.one
    assert audit.verify.__wrapped__.__globals__["one"] is audit.one
    audit.eligible(fixture())


@pytest.mark.parametrize("key", ("all", "remainder", "prefix", "stopped"))
def test_reject_group_drift(key):
    packet = fixture()
    packet["numerical"][key]["maximum"]["target"] = LIMIT * 2
    with pytest.raises(ValueError, match="failed scoring"):
        audit.eligible(packet)


def test_late_transfer_must_beat_both():
    packet = fixture()
    packet["results"]["effects"]["16K"]["all"]["A_minus_D"]["ci95"][0] = 0
    with pytest.raises(ValueError, match="no gain"):
        audit.eligible(packet)
