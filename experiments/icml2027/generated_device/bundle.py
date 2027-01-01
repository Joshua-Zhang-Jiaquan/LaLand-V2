"""Verify one completed synthetic worker, independent of its billing state."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import stat

from .entry import canonical, pin, require, spec, check_review, RID
from .verify_result import validate


NAMES = ("n1", "n2", "nr", "c1", "c2", "cr")
ORDER = (
    "manifest",
    "review",
    "spec",
    "entered",
    *(f"event-{n}" for n in range(1, 7)),
    "report",
    "summary",
    "exit",
)


def _blob(path):
    info = path.lstat()
    require(
        not info.st_mode & 0o077
        and stat.S_ISREG(info.st_mode)
        and info.st_nlink == 1
        and 0 < info.st_size <= 16 * 1024**2,
        "nonprivate or invalid worker result",
    )
    raw = path.read_bytes()
    after = path.lstat()
    require(
        len(raw) == info.st_size
        and all(
            getattr(after, k) == getattr(info, k)
            for k in (
                "st_dev",
                "st_ino",
                "st_mode",
                "st_size",
                "st_mtime_ns",
                "st_ctime_ns",
            )
        ),
        "worker file changed during replay",
    )
    value = json.loads(raw)
    require(
        type(value) is dict and canonical(value) + b"\n" == raw,
        "noncanonical worker result",
    )
    return value, sha256(raw).hexdigest()


def expected_event(report, index, ticket):
    name = NAMES[index]
    return dict(
        manifest=ticket,
        event=name,
        objective=report["updates"][name]["metrics"]["objective"],
        paired={
            key.split("_vs_")[1]: value
            for key, value in report["comparisons"].items()
            if key.startswith(name + "_vs_")
        },
        peaks=report["instrumented"][index]["peaks"],
    )


def replay(folder, ticket, expected=None):
    """Return a case-free summary and a private digest of all JSON worker outputs."""
    require(
        pin(ticket) and (expected is None or pin(expected)), "bad independent digest"
    )
    require(
        folder.resolve(strict=True) == folder
        and folder.is_dir()
        and not folder.stat().st_mode & 0o077,
        "invalid attempt directory",
    )
    names = {k + ".json" for k in ORDER} | {"worker.log"}
    require({p.name for p in folder.iterdir()} == names, "worker tree mismatch")
    log = (folder / "worker.log").lstat()
    require(
        stat.S_ISREG(log.st_mode) and log.st_nlink == 1 and not log.st_mode & 0o077,
        "invalid private log",
    )
    data, hashes = {}, {}
    for key in ORDER:
        data[key], hashes[key] = _blob(folder / (key + ".json"))
    receipt = sha256(canonical(hashes)).hexdigest()
    require(
        hashes["manifest"] == ticket and (expected is None or receipt == expected),
        "changed private receipt",
    )
    meta = data["manifest"]
    review = data["review"]
    check_review(review)
    require(
        set(meta)
        == {
            "commit",
            "release",
            "name",
            "spec",
            "review",
            "phase",
            "created",
            "before",
            "inputs",
        }
        and pin(meta["commit"])
        and meta["name"] == RID + "/001"
        and meta["phase"] == "diagnose"
        and meta["inputs"] == {}
        and type(meta["before"]) is int
        and meta["before"] == 0
        and type(meta["created"]) is int
        and meta["created"] > 0
        and meta["release"] == review["release"]
        and hashes["spec"] == meta["spec"] == review["trial"]
        and hashes["review"] == meta["review"]
        and canonical(data["spec"]) == canonical(spec()),
        "mismatched diagnostic inputs",
    )
    start = data["entered"].get("started_ns")
    end = data["exit"].get("ended_ns")
    require(
        type(start) is type(end) is int
        and 0 < start < end
        and end - start <= spec()["minutes"] * 60_000_000_000
        and canonical(data["entered"])
        == canonical(dict(manifest=ticket, started_ns=start))
        and canonical(data["exit"])
        == canonical(dict(manifest=ticket, status=0, entered_ns=start, ended_ns=end)),
        "launcher did not complete",
    )
    report = data["report"]
    summary = validate(report)
    require(
        canonical(data["summary"]) == canonical(summary),
        "inconsistent numerical outcome",
    )
    require(
        all(start <= w["start_ns"] < w["end_ns"] <= end for w in report["workers"]),
        "rank clock outside launcher lifetime",
    )
    for i in range(6):
        require(
            canonical(data["event-" + str(i + 1)])
            == canonical(expected_event(report, i, ticket)),
            "progress event disagrees with final report",
        )
    require({p.name for p in folder.iterdir()} == names, "worker tree changed")
    return summary, receipt


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--receipt")
    args = parser.parse_args()
    out, witness = replay(args.work, args.manifest, args.receipt)
    if args.receipt:
        print(json.dumps(out, indent=2, sort_keys=True, allow_nan=False))
    else:
        print(witness)
