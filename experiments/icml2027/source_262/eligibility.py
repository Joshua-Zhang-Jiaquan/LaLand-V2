"""Bind observations to completed reader-specific decisions and independent receipts."""

import boundary_snapshot as boundaries
from cycle_four_audit import gates
from donor_65.members import read, require, sha
from shared_stages.capture import identity
from window_gain import __main__ as window

ARMS = ("F1", "F2")
STEPS = (11394, 11650)
WIDTHS = {8834: 16384, 10882: 65536, 11394: 131072, 11650: 262144}


def validate(row, arm, step):
    require(
        type(step) is int
        and step in (128, *WIDTHS)
        and arm in ARMS
        and row["arm"] == arm
        and row["through"] == step
        and row["passed"] is (None if step == 128 else True)
        and gates.is_hash(row["chain"]),
        "invalid decision",
    )
    expected = [s for s in WIDTHS if s <= step]
    require(len(row["gates"]) == len(expected), "wrong number of training gates")
    for item, k in zip(row["gates"], expected, strict=True):
        require(
            item["step"] == k
            and item["width"] == WIDTHS[k]
            and item["primary"] is True
            and item["passed"] is True
            and item["probe_131072"] is (True if k in (10882, 11650) else None),
            "missing primary or additional probe",
        )
    return row["chain"]


def admit(root, arm, step, boundary, chain):
    require(
        arm in ARMS
        and type(step) is int
        and step in STEPS
        and gates.is_hash(boundary)
        and gates.is_hash(chain)
        and chain != boundary,
        "supply an eligible arm, checkpoint boundary and separate decision",
    )
    public = read(boundaries.HERE / "evidence" / f"{arm}-{step}.json", boundary)
    current = identity(arm, step, public)
    registration = window.TICKET
    ticket = gates.read(
        gates._file(root / "locks" / window.campaign.VERSION, registration + ".json")
    )
    require(
        window.commitment(ticket) == registration
        and ticket["panel"] == window.layout.PANEL
        and ticket["version"] == window.campaign.VERSION,
        "training registration changed",
    )
    folder = root / "results" / f"iterative-v4-{arm.lower()}-s42"
    decisions = []
    for cursor in (128, *WIDTHS):
        result = gates.audit(
            folder,
            cursor,
            ticket=ticket,
            expected=registration,
            parent=decisions[-1] if decisions else None,
        )
        decisions.append(validate(result, arm, cursor))
        if cursor == step:
            break
    require(
        decisions[-1] == chain and len(set(decisions)) == len(decisions), "chain drift"
    )
    keys = dict(
        current=f"step-{step:06d}.json",
        development=f"dev-{step}.json",
        profile=f"profile-{WIDTHS[step]}.json",
        replay=f"replay-{WIDTHS[step]}.json",
    )
    if step == 11650:
        keys["extra"] = "gate-131072-11650.json"
    for key, filename in keys.items():
        require(
            sha(gates._file(folder, filename)) == public["sidecars"][key],
            "changed sidecar",
        )
    meta, data = window.take(root, arm, step, ticket, current["checkpoint"])
    require(
        meta["checkpoint"] == current["checkpoint"]
        and not meta["blocked"]
        and meta["reported_gate"] is True
        and data["split"] == "development"
        and data["span"] == WIDTHS[step]
        and data["retrieve"] is True
        and data["causal"] == public["development_nll"],
        "training and development anchor mismatch",
    )
    return dict(
        identity=current,
        boundary=boundary,
        decisions=decisions,
        registration=registration,
        evidence=meta["evidence"],
    )
