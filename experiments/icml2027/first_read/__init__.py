"""Development records for testing training with a second read and predicting with one."""

from hashlib import sha256
from math import isfinite
from pathlib import Path

from endpoint_correction import AUDIT, CASES, STEP, WIDTHS, fetch, fingerprint, need, valid

HERE = Path(__file__).resolve().parent
DESIGN = "dd2dd2bd0526cda7308c81295117afbff94b8e123cacd6858d7c148841bab111"
PAIRS = {"F1": "F2", "H1": "H2"}


def boundary(arm, pin):
    need(arm in PAIRS and sha256((HERE / "DESIGN.md").read_bytes()).hexdigest() == DESIGN,
         "changed design or unknown single-read arm")
    record = fetch(HERE.parent / "boundary_snapshot" / "evidence" / f"{arm}-{STEP}.json", pin)
    need(
        record["arm"] == arm and record["seed"] == 42 and record["reported_gate"] is True
        and record["width"] == 524288 and record["step"] == STEP and record["positions"] == 10**10
        and valid(record["checkpoint"]) and valid(record["sidecars"]["development"]),
        "not a completed single-query reader",
    )
    return record


def first_row(frame, header, original, i):
    need(set(frame) == {"tag", "audit", "scores"}
         and frame["tag"] == fingerprint([header, original, i])
         and frame["audit"] is (i in AUDIT) and set(frame["scores"]) == set(WIDTHS),
         "wrong single-read record")
    for values in frame["scores"].values():
        need(set(values) == {"one", "one_no_pointer"}
             and all(type(x) is float and isfinite(x) and 0 < x < 1e6 for x in values.values()),
             "malformed losses")
    return {"domain": original["domain"], "id": original["id"], **frame["scores"]}


def merge(one, multiple):
    need(len(one) == len(multiple) == 256, "unmatched number of sources")
    rows = []
    for x, y in zip(one, multiple, strict=True):
        need((x["domain"], x["id"]) == (y["domain"], y["id"]), "different source order")
        item = dict(domain=x["domain"], id=x["id"])
        for key in WIDTHS:
            a, b = x[key], y[key]
            item[key] = dict(a, live=b["live"], off=b["neither"],
                             live_no_pointer=b["live_no_pointer"], off_no_pointer=b["neither_no_pointer"])
        rows.append(item)
    return rows
