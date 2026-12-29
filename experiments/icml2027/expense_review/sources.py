"""Rebuild historical launch manifests from public Git objects alone. No execution."""

from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import subprocess

REVISION = "311e582d3e4cda74b2f7465e547d7b537b7b1825f6564e4bbcfa3a72e413ac13"
LEDGER = "c642144d8ae12338f3e69c8907d35649d23f21df056775bada7152a2041fc010"
STAGING = "6c6c17dfc6a29d5fc7cb209192a198c9ff26870f5da6d2b4c153635eef27b37e"
BASE = Path(__file__).resolve().parents[3]
ROOTS = ("experiments/hl-block200", "experiments/icml2027")
REPORTS = "results/icml2027"


def check(ok, why):
    if not ok:
        raise ValueError(why)


def git(*args, data=b""):
    env = dict(
        os.environ,
        GIT_NO_REPLACE_OBJECTS="1",
        GIT_NO_LAZY_FETCH="1",
        GIT_ALLOW_PROTOCOL="",
        GIT_TERMINAL_PROMPT="0",
    )
    return subprocess.run(
        ["git", "-C", str(BASE), *args], input=data, stdout=subprocess.PIPE, check=True, env=env
    ).stdout


def valid(key):
    return type(key) is str and re.fullmatch("[a-f0-9]{64}", key)


def inventory(records, roots, suffixes):
    files = {}
    for item in records.split(b"\0"):
        if not item:
            continue
        meta, name = item.decode("utf8").split("\t", 1)
        if not name.endswith(suffixes) or "tests" in name.split("/"):
            continue
        mode, kind, oid = meta.split()
        check(
            mode in ("100644", "100755")
            and kind == "blob"
            and valid(oid)
            and re.fullmatch("[A-Za-z0-9_./-]+", name)
            and name not in files
            and not set(name.split("/")).intersection((".", "..", ""))
            and any(name.startswith(p + "/") for p in roots),
            "invalid Git tree entry",
        )
        files[name] = oid
    check(files, "no source inventory")
    return files


def unpack(raw, batch):
    stream = BytesIO(raw)
    for path, oid in batch:
        obj, kind, count = stream.readline().split()
        check(kind == b"blob" and obj == oid.encode() and count.isdigit(), "different object")
        data = stream.read(int(count))
        check(
            len(data) == int(count)
            and stream.read(1) == b"\n"
            and sha256(b"blob " + count + b"\0" + data).hexdigest() == oid,
            "different blob",
        )
        yield path, data
    check(stream.read() == b"", "extra response")


def blobs(commit, roots, suffixes):
    check(valid(commit), "wrong revision format")
    git("merge-base", "--is-ancestor", commit, REVISION)
    raw = git("ls-tree", "--full-tree", "-rz", commit, "--", *roots)
    entries = list(inventory(raw, roots, suffixes).items())
    for start in range(0, len(entries), 32):
        batch = entries[start : start + 32]
        data = "".join(oid + "\n" for _, oid in batch).encode()
        yield from unpack(git("cat-file", "--batch", data=data), batch)


def replay(commit, expected):
    digest = sha256()
    counts = Counter()
    for name, data in blobs(commit, ROOTS, (".py", ".sh", ".json")):
        digest.update(f"{sha256(data).hexdigest()}  {name}\n".encode())
        counts[name.rsplit(".", 1)[-1]] += 1
    check(digest.hexdigest() == expected, "manifest mismatch")
    return dict(commit=commit, release=expected, files=sum(counts.values()), formats=dict(counts))


def attempts(bill):
    check(
        bill["cards_per_attempt"] == 8
        and bill["closed"] == 37
        and len(bill["attempts"]) == 38
        and not bill["live"],
        "different accounting snapshot",
    )
    jobs = {}
    sources = {}
    for row in bill["attempts"]:
        run = row["run"]
        c = row["commit"]
        check(
            run not in jobs
            and row["attempt"] == "001"
            and valid(c)
            and valid(row["release"])
            and valid(row["spec"])
            and sources.setdefault(c, row["release"]) == row["release"],
            "unexpected attempt, incomplete or conflicting identity",
        )
        check(
            row["status"] == ("unresolved" if run == "s33-untied-s42" else "job_succeeded"),
            "changed terminal status",
        )
        jobs[run] = row
    check("s33-untied-s42" in jobs and len(sources) == 7, "missing attempt or release")
    return jobs, sources


def match(jobs, reports):
    seen = set()
    for r in reports.values():
        rec = r.get("receipt") if isinstance(r, dict) else None
        if not isinstance(rec, dict) or "commit" not in rec:
            continue
        name = rec["id"]
        row = jobs[name]
        check(
            row["status"] == "job_succeeded"
            and name not in seen
            and rec["attempts"] == 1
            and all(row[k] == rec[k] for k in ("commit", "release", "spec"))
            and abs(rec["scheduler_gpu_hours"] - 8 * row["running_ms"] / 3600000) < 1e-10,
            "receipt mismatch",
        )
        seen.add(name)
    check(
        set(jobs) - seen
        == {
            "qualify-memory-v1",
            "qualify-pairs-8e7e9874e649",
            "s33-untied-s42",
            "score-context",
            "score-protected",
            "score-r8",
        },
        "unexpected receipt set",
    )
    for name in ("s23", "s24"):
        r = reports["screens/" + name + "-projection.json"]
        check(
            r["arm"].startswith(name + "-")
            and r["arm"] in seen
            and all(r[k] == jobs[r["arm"]][k] for k in ("commit", "release")),
            "projection identity",
        )
    check(
        reports["qualification/synthetic-restart.json"]["release_sha256"]
        == jobs["qualify-pairs-8e7e9874e649"]["release"],
        "synthetic profile identity",
    )
    return seen


def audit():
    data = {
        name[len(REPORTS) + 1 :]: body for name, body in blobs(REVISION, (REPORTS,), (".json",))
    }
    check(sha256(data["qualification/billed-37.json"]).hexdigest() == LEDGER, "different ledger")
    reports = {name: json.loads(raw) for name, raw in data.items()}
    jobs, sources = attempts(reports["qualification/billed-37.json"])
    seen = match(jobs, reports)
    records = []
    for commit, pin in sorted(sources.items()):
        row = replay(commit, pin)
        selected = {name for name, r in jobs.items() if r["commit"] == commit}
        row.update(
            attempts=len(selected),
            direct_receipts=len(selected & seen),
            unresolved=sum(jobs[name]["status"] == "unresolved" for name in selected),
        )
        records.append(row)
    return dict(
        protocol="published-source-replay-v1",
        ledger_sha256=LEDGER,
        snapshot=REVISION,
        execution_verified=False,
        scheduler_visibility=False,
        approved=False,
        attempt_records=len(jobs),
        direct_receipts=len(seen),
        without_direct_receipt=sorted(set(jobs) - seen),
        training_receipts=sum(jobs[name]["phase"] == "screen" for name in seen),
        closed=37,
        unresolved=1,
        historical=records,
        separate_staging=replay(REVISION, STAGING),
    )


if __name__ == "__main__":
    print(json.dumps(audit(), allow_nan=False, sort_keys=True, indent=2))
