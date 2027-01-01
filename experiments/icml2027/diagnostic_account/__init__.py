"""Terminal D2 diagnostic bills in integer H100-milliseconds. No dispatch or credit."""

import hashlib
import json
from pathlib import Path

from qr7_capacity import BEGIN, END, PER_GROUP, TERMINAL, WIDTH

STAGE = Path(__file__).resolve().parents[1] / "stage_account/evidence.json"
STUDIES = (("numerical", 30), ("throughput", 120))
FIELDS = {"study", "status", "created_ms", "end_ms", "billed_ms", "closed_sha256"}
HOUR = 3_600_000


def require(ok, message):
    if not ok:
        raise ValueError(message)


def pin(value):
    return type(value) is str and len(value) == 64 and set(value) <= set("0123456789abcdef")


def unique(items):
    obj = dict(items)
    require(len(obj) == len(items), "duplicate JSON key")
    return obj


def read(path, expected):
    require(pin(expected) and path.is_file() and not path.is_symlink(), "invalid file or pin")
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == expected, "changed input")
    return raw


def _current():
    import qr7_account

    require(qr7_account.stage.ROOT / "stage_account/evidence.json" == STAGE, "different stage")
    return qr7_account.current()


def _opening(stage_pin):
    read(STAGE, stage_pin)
    base = _current()
    read(STAGE, stage_pin)
    phases, campaign = base["phases"], base["campaign"]
    require(
        base["reader_cutoffs"] == ["11"] * 4
        and base["reader_holds"] == campaign["original_hold"] == 0,
        "four final reader closures required",
    )
    require(
        base["open_qr7_cards"] == PER_GROUP == 32
        and WIDTH == 8
        and campaign["qr7_paid"] == 0
        and campaign["qr7_hold"] == phases["transfer"]["qr7_hold"] > 0
        and phases["diagnose"]["limit"] == 500 * HOUR
        and campaign["limit"] == 7500 * HOUR,
        "unexpected reservation or budget",
    )
    for row in phases.values():
        require(
            row["limit"] == sum(row[k] for k in (
                "original_paid", "original_hold", "qr7_paid", "qr7_hold", "room"
            )),
            "inconsistent opening balance",
        )
    for k, value in campaign.items():
        require(sum(r[k] for r in phases.values()) == value, "inconsistent campaign totals")
    return base


def account(path, *, sha256):
    """Validate one complete, independently pinned export against the public reader account."""
    data = json.loads(read(Path(path), sha256), object_pairs_hook=unique)
    require(type(data) is dict and data.keys() == {"stage_sha256", "entries"}, "wrong fields")
    entries = data["entries"]
    require(type(entries) is list and len(entries) in (1, 2), "expected one or two closures")
    before = _opening(data["stage_sha256"])
    pools = dict(diagnose=before["phases"]["diagnose"], campaign=before["campaign"])
    paid = 0
    rows, proofs = [], set()
    previous_end = before["cutoff_ms"]
    for i, rec in enumerate(entries):
        study, minutes = STUDIES[i]
        require(type(rec) is dict and rec.keys() == FIELDS, "wrong terminal fields")
        status, proof = rec["status"], rec["closed_sha256"]
        require(
            rec["study"] == study and type(status) is str and status in TERMINAL,
            "unexpected study order or status",
        )
        require(pin(proof) and proof not in proofs, "missing or repeated closure")
        proofs.add(proof)
        created, end, bill = (rec[k] for k in ("created_ms", "end_ms", "billed_ms"))
        require(
            all(type(x) is int for x in (created, end, bill))
            and 0 < previous_end <= created <= end < 2**63
            and 0 <= bill <= end - created
            and (status != "job_succeeded" or bill > 0),
            "invalid terminal clocks",
        )
        if i:
            require(rows[0]["success_in_limit"], "numerical prerequisite failed")
        previous_end = end
        limit = minutes * 60_000
        # Four unresolved QR7 bookings consume 32 cards throughout the snapshot.
        capacity_ok = BEGIN * 1000 <= created < END * 1000 and end <= END * 1000
        room = min(x["room"] for x in pools.values()) - paid
        budget_ok = max(limit, bill) * WIDTH <= room
        paid += bill * WIDTH
        rows.append(dict(
            study=study, status=status, limit_ms=limit, billed_ms=bill, charge_ms=bill * WIDTH,
            overrun_ms=max(0, bill - limit), capacity_ok=capacity_ok, budget_ok=budget_ok,
            success_in_limit=(
                status == "job_succeeded" and bill <= limit and capacity_ok and budget_ok
            ),
        ))
    return dict(
        entries=rows,
        credit_ms=0,
        charge_ms=paid,
        qr7_cards=before["open_qr7_cards"],
        stage_sha256=data["stage_sha256"],
        input_sha256=sha256,
        **{
            name: dict(prior_paid=r["original_paid"], qr7_hold=r["qr7_hold"],
                       limit=r["limit"], paid=r["original_paid"] + paid, room=r["room"] - paid)
            for name, r in pools.items()
        },
    )
