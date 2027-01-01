"""Separate charges, reservations, retained training and qualifying optimizer time."""

from pathlib import Path
import hashlib
import math

from restart_audit import check, read, digest, file_hash, ARMS
from boundary_snapshot.report import verify
from commitment_review.replay import cumulative

ROOT = Path(__file__).resolve().parent.parent
FIRST = read(
    ROOT / "restart_audit/reservation.json",
    "ce42496225e9a2c1b2a1a26e9e36704928220954e0bcdc3bd1e5f925519b5f7b",
)
STOPPED = read(ROOT / "restart_audit/stopped.json", FIRST["prior"])
PROJECT = "d138e8ed58cb65041558f2c714a587c35dbe06053ec686e9d5f4da554dde598f"
QUOTAS = dict(
    diagnose=500,
    screen=900,
    finalist=500,
    confirmation=2400,
    transfer=1600,
    evaluate=900,
    reserve=700,
)
STOPS = (10882, 11002, 11394, 11514, 11650, 11770, 11778)
PHASES = (
    "screen",
    "finalist",
    "finalist",
    "finalist",
    "finalist",
    "reserve",
    "reserve",
)


def meta(arm, n):
    return read(ROOT / "boundary_snapshot/evidence" / f"{arm}-{n}.json")


def identity(x):
    return type(x) is str and len(x) == 64 and set(x) <= set("0123456789abcdef")


def take(private, arm, attempt, closed, prior):
    """Bind the local request, review and scheduler receipt without exposing job IDs."""
    i = attempt - 5
    name = f"iterative-v4-{arm.lower()}-s42"
    d = private / "ledger" / name / f"{attempt:03d}"
    check(d.is_dir() and d.resolve() == d, "redirected attempt")
    hashes = {}

    def load(n):
        p = d / f"{n}.json"
        hashes[n] = file_hash(p)
        return read(p, hashes[n])

    s, r, m, c, receipt = map(
        load, ("spec", "request", "manifest", "config", "receipt")
    )
    review = m["iterative_review"]
    check(identity(review), "review missing")
    t = read(private / "locks/iterative-v4" / (review + ".json"))
    mins = s["minutes"]
    step = 9728 if i == 0 else STOPS[i - 1]
    parent = dict(file=f"step-{step:06d}.pt", step=step, sha256=prior)
    check(
        t["commit"] == m["commit"] == FIRST["worker"]
        and m["release"] == t["release"] == FIRST["release"]
        and t["version"] == "iterative-v4"
        and digest(t) == review
        and t["recipes"][name] == digest(c)
        and t["attempts"][name] == d.name
        and t["minutes"][name] == mins
        and t["cursors"][name] == digest(parent)
        and t["billing"]
        == PROJECT
        == hashlib.sha256(r["project_id"].encode()).hexdigest()
        and t["minimum_hours"] == 500
        and t["target_positions"] == 10**10
        and c["seed"] == t["seed"] == 42
        and c["arm"] == arm
        and c["steps"] == STOPS[i]
        and s["id"] == c["id"] == name
        and s["phase"] == m["phase"] == PHASES[i]
        and m["spec"] == hashes["spec"]
        and m["name"] == name + "/" + d.name
        and r["name"] == "laland-v2-ic27-" + name + "-" + d.name
        and str(r["task_priority"]) == "4"
        and int(r["max_running_time_ms"]) == 60000 * mins
        and receipt["job_id"]
        and len(r["framework_config"])
        == r["framework_config"][0]["instance_count"]
        == 1,
        "changed request or review",
    )
    if not i:
        check(
            review == FIRST["ticket"]
            and hashes["manifest"] == FIRST["readers"][arm]["manifest"],
            "unlinked recovery",
        )
    charge = None
    if closed:
        x = load("closed")
        check(
            x["status"] == "job_succeeded" and x["job_id"] == receipt["job_id"],
            "successful closure required",
        )
        charge = int(x["running_time_ms"])
        check(str(charge) == str(x["running_time_ms"]), "clock mismatch")
    check(
        all(v == file_hash(d / (k + ".json")) for k, v in hashes.items()),
        "changing record",
    )
    return (
        dict(
            evidence=digest(hashes),
            minutes=mins,
            review=review,
            through=STOPS[i],
            billed_ms=charge,
            parent=prior,
        ),
        receipt["job_id"],
    )


def collect(private, marks):
    """Each mark is the last terminal attempt, with + for one open reservation."""
    check(len(marks) == 4, "four cutoffs required")
    result, ids = {}, set()
    for arm, mark in zip(ARMS, marks, strict=True):
        final = int(mark.removesuffix("+"))
        active = mark.endswith("+")
        check(
            str(final) + ("+" if active else "") == mark
            and 4 <= final <= 11
            and 5 <= final + active <= 11,
            "bad cutoff",
        )
        rows = []
        for k in range(5, final + active + 1):
            parent = (
                FIRST["readers"][arm]["parent"]
                if k == 5
                else meta(arm, STOPS[k - 6])["checkpoint"]
            )
            item, jid = take(private, arm, k, k <= final, parent)
            check(jid not in ids, "duplicate scheduler identity")
            ids.add(jid)
            rows.append(item)
        result[arm] = rows
    calculate(result)
    return result


def calculate(items):
    check(set(items) == set(ARMS), "four arms required")
    spent = dict(FIRST["cost"]["before"])
    spent["diagnose"] += float(cumulative()[2])
    held = dict.fromkeys(spent, 0.0)
    snapshots, evidence = {}, set()
    for arm in ARMS:
        batch = items[arm]
        check(1 <= len(batch) <= len(STOPS), "bad attempt count")
        d = meta(arm, 8954)
        verify(d)
        baseline = d["cumulative_optimizer_gpu_hours"]
        recovered = STOPPED["reader"][arm]["retained_optimizer_h"]
        excluded = recovered - baseline
        parent = FIRST["readers"][arm]["parent"]
        check(
            excluded > 0 and parent == STOPPED["reader"][arm]["checkpoint"],
            "bad interruption",
        )
        eligible, stop = baseline, 8954
        for i, item in enumerate(batch):
            ms, minutes = item["billed_ms"], item["minutes"]
            fingerprint = item["evidence"]
            check(
                identity(fingerprint)
                and fingerprint not in evidence
                and identity(item["review"])
                and (i != 0 or item["review"] == FIRST["ticket"])
                and item["through"] == STOPS[i]
                and type(minutes) is int
                and 15 <= minutes <= 2880
                and item["parent"] == parent
                and d["reported_gate"] is not False,
                "broken reservation or parent chain",
            )
            evidence.add(fingerprint)
            if ms is None:
                check(i == len(batch) - 1, "open predecessor")
                held[PHASES[i]] += minutes * 8 / 60
                continue
            check(type(ms) is int and 0 < ms <= minutes * 60000, "invalid charge")
            h = ms / 450000
            spent[PHASES[i]] += h
            stop = STOPS[i]
            prior = d
            d = meta(arm, stop)
            verify(d, prior)
            delta = d["cumulative_optimizer_gpu_hours"] - (
                recovered if not i else prior["cumulative_optimizer_gpu_hours"]
            )
            check(
                0 < delta <= h and d["step"] == stop and d["arm"] == arm,
                "invalid update hours",
            )
            eligible += delta
            check(
                math.isclose(
                    eligible,
                    d["cumulative_optimizer_gpu_hours"] - excluded,
                    abs_tol=1e-10,
                ),
                "updated twice or lost time",
            )
            parent = d["checkpoint"]
        snapshots[arm] = dict(
            eligible=eligible,
            excluded=excluded,
            stop=stop,
            checkpoint=parent if stop != 8954 else d["checkpoint"],
        )
    check(
        set(spent) == set(QUOTAS)
        and all(0 <= spent[k] + held[k] <= v for k, v in QUOTAS.items()),
        "phase overrun",
    )
    return snapshots, spent, held
