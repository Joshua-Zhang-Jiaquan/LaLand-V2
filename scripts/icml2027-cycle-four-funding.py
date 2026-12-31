"""Host-side funding and inventory checks. No submission entry point.

Run against the original worker checkout. The alternative billing project is
accepted only for the four registered continuations on the same GPU pool.
"""

from decimal import Decimal
import hashlib
import json
import subprocess
from types import SimpleNamespace

from confirmation_training.binding import bind
from cycle_four import campaign as c
from data import read
from dispatch_guard import admission
from ops import controller as ops
from phase_c_handoff import operator as handoff
from phase_c_intake import operator as intake, reservation

ALTERNATIVE = "d138e8ed58cb65041558f2c714a587c35dbe06053ec686e9d5f4da554dde598f"
CAUSE = "Job has been terminated due to insufficient cost"
require = c.require


def project_pin(project):
    value = hashlib.sha256(project.encode("utf-8")).hexdigest()
    require(value == ALTERNATIVE, "unrecognized billing project")
    return value


def verify_events(ids, page):
    rows = page["events"]
    require(
        len(ids) == len(set(ids)) == 4 and len(rows) == int(page["total"]),
        "partial history",
    )
    stops = [x for x in rows if x["reason"] == "JobStopping"]
    require(
        len(stops) == 4
        and {x["object_id"] for x in stops} == set(ids)
        and all(
            x["object_type"] == "job"
            and x["message"] == CAUSE
            and int(x["first_timestamp"]) == int(x["last_timestamp"]) == 1798709295000
            for x in stops
        ),
        "unverified stop reason",
    )


def stopped(private):
    ids = []
    for arm in c.ROSTER:
        work = private / "ledger" / c.design(arm)["id"] / "004"
        closed = read(work / "closed.json")
        jid = read(work / "receipt.json")["job_id"]
        job = ops.q("GetJob", dict(job_id=jid))
        ops.verify(job, read(work / "request.json"))
        require(
            job["job_id"] == closed["job_id"] == jid
            and job["status"] == closed["status"] == "job_stopped"
            and int(job["running_time_ms"]) == int(closed["running_time_ms"]) > 0,
            "changed closure",
        )
        ids.append(jid)
    verify_events(
        ids,
        ops.q(
            "ListJobEvents",
            dict(
                PageNumber=1,
                page_size=100,
                filter=dict(object_type="job", object_ids=ids),
            ),
        ),
    )


def project_row(action, workspace, project):
    params = dict(
        page=1, page_size=100, filter=dict(workspace_id=workspace, use_gpu=True)
    )
    result = json.loads(
        subprocess.check_output(
            ["qz", "project", action, "--data", json.dumps(params)],
            text=True,
            timeout=90,
        )
    )["Result"]
    (row,) = [x for x in result["items"] if x["id"] == project]
    return row


def funding(template, project):
    project_pin(project)
    workspace = template["workspace_id"]
    member = project_row("GetProjectForPage", workspace, project)
    require(
        member["is_member"] is True and int(member["priority_name"]) >= 4,
        "project membership or priority unavailable",
    )
    funds = project_row("GetProjectListV2", workspace, project)
    for key in ("member_remain_budget", "remain_budget"):
        amount = Decimal(funds[key])
        require(amount.is_finite() and amount > 0, "funding unavailable")


def shape(req):
    if req["project_id"] == ops.PROJECT:
        return reservation.shape(req)
    project_pin(req["project_id"])
    allowed = [reservation.PREFIX + c.design(arm)["id"] + "-" for arm in c.ROSTER]
    number = req["name"][-3:]
    require(
        number.isdecimal() and int(number) >= 5 and req["name"][:-3] in allowed,
        "unexpected alternative allocation",
    )
    bind(
        reservation.shape,
        ops=SimpleNamespace(PROJECT=req["project_id"], GROUP=ops.GROUP),
    )(req)


def capacity(private, template, pilot):
    """Reuse the full receipt catalog, reservation and live commitment checks."""
    catalog = bind(reservation.catalog, shape=shape)
    view = SimpleNamespace(
        catalog=catalog, charge=reservation.charge, reconcile=reservation.reconcile
    )
    account = bind(intake.account, reservation=view)
    return bind(handoff.capacity, admission=SimpleNamespace(account=account))(
        private, template, pilot
    )


def room(snapshot, count, phase, minutes):
    funds = snapshot["charged_and_reserved"]
    reserve = count * 8 * minutes / 60
    require(
        1 <= count <= 4
        and snapshot["committed"] + count * 8 <= ops.CAP
        and funds[phase] + reserve <= ops.PHASE_HOURS[phase]
        and sum(funds.values()) + reserve <= sum(ops.PHASE_HOURS.values()),
        "insufficient capacity for wave",
    )
    c.check_calendar(minutes)
