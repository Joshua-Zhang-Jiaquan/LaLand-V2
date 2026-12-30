"""Independent, offline corroboration of one registered 524K trainer-hour crossing."""

from hashlib import sha256
import json
import math
import re

FIRST, BOUNDARY, PROFILE, LAST = 11649, 11650, 11770, 11778
STOPS = {BOUNDARY, PROFILE, LAST}
RESTORES = STOPS | {11651, 11652}
EARLIER = {
    1, 2, 120, 128, 512, 8834, 8835, 8836, 8954, 10882, 10883, 10884, 11002,
    11394, 11395, 11396, 11514,
}
STEPS = range(FIRST, LAST + 1)


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _fields(row, names):
    _require(type(row) is dict and set(row) == set(names.split()), "wrong projection fields")


def _hex(x, n=64):
    return type(x) is str and re.fullmatch(r"[0-9a-f]+", x) is not None and len(x) == n


def _positive(x):
    return type(x) in (int, float) and 0 < x < math.inf


def digest(packet):
    """Compute the case-free commitment. Its independent authorization is external."""
    try:
        raw = json.dumps(packet, sort_keys=True, allow_nan=False, separators=(",", ":"))
    except TypeError as exc:
        raise ValueError("invalid projection") from exc
    return sha256(raw.encode("ascii")).hexdigest()


def _ordered(rows):
    _require(type(rows) is list, "ordered rows required")
    out = {}
    last = FIRST - 1
    for r in rows:
        step = r.get("step") if type(r) is dict else None
        _require(type(step) is int and last < step <= LAST, "unknown or reordered step")
        out[step] = r
        last = step
    return out


def _inventory(row, width, repeat=False):
    keys = "span retrieve rows trials constructed linked sha256"
    _fields(row, keys if repeat else keys + " step hours promotion")
    flag = row["retrieve"]
    _require(type(flag) is bool and _hex(row["sha256"]), "missing full-check evidence")
    expected = (width, 256, 40, 40, 32) if flag else (width, 256, 0, 0, 0)
    for key, value in zip(("span", "rows", "trials", "constructed", "linked"), expected):
        _require(type(row[key]) is int and row[key] == value, "incomplete development inventory")
    if repeat:
        _require(flag, "missing 131K repeat")


def _history(packet):
    rows = _ordered(packet["training"])
    docs = _ordered(packet["development"])
    _require(list(rows) == list(STEPS), "incomplete history")
    _inventory(packet["repeat"], 131072, repeat=True)
    seen = {packet["repeat"]["sha256"]}
    previous = 1.0
    for step, row in rows.items():
        _fields(row, "step width hours dev")
        width = 262144 if step <= BOUNDARY else 524288
        _require(type(row["width"]) is int and row["width"] == width, "incorrect training width")
        _require(_positive(row["hours"]) and row["hours"] > previous, "invalid trainer clock")
        previous = row["hours"]
        _require(row["dev"] is (step in docs), "development marker differs from inventory")
        if step in docs:
            doc = docs[step]
            _inventory(doc, width)
            _require(
                _positive(doc["hours"])
                and doc["hours"] == previous
                and doc["sha256"] not in seen
                and doc["promotion"] is (True if step in (BOUNDARY, LAST) else None),
                "unverified or failed development check",
            )
            seen.add(doc["sha256"])
    return rows, docs


def _events(costs):
    """Validate the observed attempt order without treating a save as a cost hit."""
    _require(type(costs) is list and costs, "missing charges")
    groups = {i: [] for i in STEPS}
    grants = {}
    clock = 0
    current = FIRST
    attempt = None
    for event in costs:
        _require(type(event) is dict, "bad cost event")
        kind = event.get("event")
        fields = "step hours attempt event"
        if kind == "exit":
            fields += " grant_sha256"
        if kind == "restored":
            fields += " checkpoint_sha256"
        _fields(event, fields)
        i, t, key = event["step"], event["hours"], event["attempt"]
        _require(type(i) is int and current <= i <= LAST, "disordered charges")
        _require(_positive(t) and t >= clock and _hex(key, 32), "invalid charge time or attempt")
        if attempt is None or kind == "admitted":
            _require(key not in grants, "reused attempt")
            attempt = key
        _require(key == attempt and key not in grants, "unreviewed attempt transition")
        if kind == "exit":
            grant = event["grant_sha256"]
            _require(_hex(grant) and grant not in grants.values(), "invalid or reused grant")
            grants[key] = grant
        groups[i].append(event)
        current, clock = i, t
    return groups, grants


def _bounds(costs, rows):
    groups, grants = _events(costs)
    previous = 0
    lower, saves, restores = {}, {}, {}
    for step, events in groups.items():
        names = [e["event"] for e in events]
        pause = "exit" in names and step not in STOPS
        restore = step in RESTORES or pause
        save = restore or rows[step]["dev"]
        expected = ["replayed"] if step == 11652 else []
        expected.append("update")
        if save:
            expected.append("checkpoint")
        if restore:
            expected.append("restored")
        if step in STOPS or pause:
            expected.extend(["exit"] if step == LAST else ["exit", "admitted"])
        _require(names == expected, "incomplete or impossible charge sequence")
        index = names.index("update")
        lower[step] = events[0]["hours"] if index else previous
        _require(
            lower[step] <= rows[step]["hours"] <= events[index]["hours"],
            "update outside charged interval",
        )
        if save:
            key = events[index]["attempt"]
            _require(key in grants, "missing grant exit")
            saves[step] = grants[key]
        if restore:
            restores[step] = events[names.index("restored")]["checkpoint_sha256"]
        previous = events[-1]["hours"]
    return lower, saves, restores


def _infer(target, rows, docs, lower):
    """Ignore all selected pin fields, including sidecar cost_steps, for this test."""
    _require(rows[FIRST]["hours"] < target, "target already reached before review range")
    observed = {i: d["retrieve"] for i, d in docs.items()}
    hits = []
    for candidate in (*STEPS, None):
        # Until the first hit every sample must be strictly below T. The last
        # prior cost event (including a replay) is a lower bound on the sample.
        if any(t >= target for i, t in lower.items() if candidate is None or i < candidate):
            continue
        if candidate is not None and rows[candidate]["hours"] < target:
            continue
        full = STOPS | ({candidate} if candidate is not None else set())
        expected = {i: i in full for i in STEPS if i in full or i % 128 == 0}
        if observed == expected:
            hits.append(candidate)
    _require(
        len(hits) == 1 and hits[0] is not None and hits[0] > BOUNDARY,
        "absent, ambiguous or earlier crossing",
    )
    return hits[0]


def _pins(packet, rows, saves, restores, step):
    pin = packet["pin"]
    _fields(pin, "step hours sha256")
    _require(
        type(pin["step"]) is int
        and pin["step"] == step
        and _positive(pin["hours"])
        and pin["hours"] == rows[step]["hours"]
        and _hex(pin["sha256"])
        and _hex(packet["terminal"]),
        "registered crossing differs from independent witness",
    )
    checkpoints = _ordered(packet["checkpoints"])
    _require(set(checkpoints) == set(saves), "missing or unexpected sidecar")
    alarm = packet["alarm"]
    _require(type(alarm) is int and 0 < alarm < FIRST, "unresolved one-hour alarm")
    costs = {"1.0": alarm}
    seen = set()
    prior = None
    for i, cp in checkpoints.items():
        _fields(cp, "step hours sha256 grant_sha256 pins cost_steps")
        value = cp["sha256"]
        _require(
            _hex(value)
            and value not in seen
            and cp["grant_sha256"] == saves[i]
            and _positive(cp["hours"])
            and cp["hours"] == rows[i]["hours"]
            and (i not in restores or restores[i] == value),
            "unverified checkpoint, restore or price",
        )
        seen.add(value)
        pins = cp["pins"]
        _require(
            type(pins) is list
            and all(type(j) is int and 1 <= j <= i for j in pins)
            and pins == sorted(set(pins)),
            "bad protected steps",
        )
        if prior is None:
            prior = {j for j in pins if j < FIRST}
            _require(EARLIER | {alarm} <= prior, "lost earlier pins")
        if i == step:
            _require(value == pin["sha256"], "wrong selected payload")
            costs[str(packet["target"])] = step
        if i in restores or i == step:
            prior.add(i)
        _require(
            set(pins) == prior
            and type(cp["cost_steps"]) is dict
            and all(type(x) is int for x in cp["cost_steps"].values())
            and cp["cost_steps"] == costs,
            "inconsistent protected steps or crossing history",
        )
    _require(checkpoints[LAST]["sha256"] == packet["terminal"], "wrong final payload")


def verify(packet, *, expected):
    """Check one independently authorized projection. Raise ValueError on a hold."""
    _fields(
        packet,
        "review_sha256 target pin terminal training costs development repeat checkpoints alarm",
    )
    _require(_hex(expected) and digest(packet) == expected, "unapproved projection")
    _require(_hex(packet["review_sha256"]), "missing upstream evidence")
    target = packet["target"]
    _require(_positive(target) and 1 < target <= 400, "out of scope target")
    rows, docs = _history(packet)
    lower, saves, restores = _bounds(packet["costs"], rows)
    step = _infer(target, rows, docs, lower)
    _pins(packet, rows, saves, restores, step)
    return dict(
        corroborated=True,
        step=step,
        hours=rows[step]["hours"],
        first_post_step=next(i for i in STEPS if rows[i]["hours"] >= target),
        pauses=sum(e["event"] == "exit" for e in packet["costs"]) - len(STOPS),
        pre_evaluation_sample_recovered=False,
    )
