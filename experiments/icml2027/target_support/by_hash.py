"""Reconstruct the registered 2,048-step cohorts by content digest without Torch."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from bridge_probe import control, index
from data import PANEL, check, sha
from cycle_four import supplement
from remote_cues.paired import strict
from remote_cues import summary
from . import classify, summarize

PAIR = "3d85e5ffcb0ea8dea0312762a4f113732c1f1ef519f7578cc1ab2c2b50dbd89f"
TICKET = "8c8a47ad74b4774793579db94277efc160a8f7e95d2afef6a548078b6602a522"
HERE = Path(__file__).parent
EVIDENCE = HERE.parent / "remote_cues/evidence"
STEP = 2048


def digest(x):
    raw = json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def read(path, expected=None):
    check(path.is_file() and not path.is_symlink(), "missing or linked artifact")
    raw = path.read_bytes()
    if expected is not None:
        check(hashlib.sha256(raw).hexdigest() == expected, "different content")
    return json.loads(raw)


def receipt(folder, ref):
    names = ["bind.json"] + [f"doc-{i:03d}.json" for i in range(236)]
    check(
        not folder.is_symlink()
        and folder.is_dir()
        and {x.name for x in folder.glob("*.json")} == set(names),
        "wrong receipt inventory",
    )
    h = hashlib.sha256()
    rows = []
    for i, name in enumerate(names, start=-1):
        p = folder / name
        check(p.is_file() and not p.is_symlink(), "changed path")
        raw = p.read_bytes()
        h.update(f"{hashlib.sha256(raw).hexdigest()}  {name}\n".encode())
        item = json.loads(raw)
        if i == -1:
            check(item == ref["binding"], "different binding")
        else:
            check(set(item) == {"ordinal", "data"} and item["ordinal"] == i, "order")
            strict(item["data"])
            rows.append(item["data"])
    check(h.hexdigest() == ref["receipt"], "different receipt")
    return rows


def documents(pilot):
    """Project each source onto its fixed 16K window. Find rows by hash only."""
    folder = pilot.parent / "hl-round2" / "panel"
    p = folder / "panel.u32"
    check(
        p.is_file()
        and not p.is_symlink()
        and not folder.is_symlink()
        and sha(p) == PANEL,
        "wrong development panel",
    )
    x = np.memmap(p, mode="r", dtype="<u4").reshape(4, 64, 16896)
    y = supplement.load(pilot)
    found = {}
    for i, domain in enumerate(summary.DOMAINS):
        for j in range(64):
            tokens = np.concatenate((x[i, j, 768:], y[i, j]))
            key = domain, hashlib.sha256(tokens).hexdigest()
            tokens.flags.writeable = False
            found[key] = tokens
    return found


def match_documents(found, rows):
    check(len(rows) == 236, "incomplete development cohort")
    result = []
    seen = set()
    for n, row in enumerate(rows):
        d, idx = divmod(n, 59)
        check(
            row["domain"] == summary.DOMAINS[d]
            and row["id"] == idx
            and row["span"] == 16384
            and row["tokens"] == 256,
            "unexpected order or width",
        )
        key = row["domain"], row["source"]
        check(key in found, "unknown development source")
        x = found[key]
        check(
            x.shape == (16384,)
            and x.dtype == np.dtype("<u4")
            and x.max() < 248070
            and hashlib.sha256(x).hexdigest() == key[1]
            and hashlib.sha256(x[-256:]).hexdigest() == row["suffix"]
            and row["suffix"] not in seen,
            "unknown or repeated development target",
        )
        result.append(x)
        seen.add(row["suffix"])
    return result


def source(root, arm, ref, paired):
    f = ref["binding"]
    check(
        digest(ref) == paired["inputs"][arm]
        and f["registration"] == TICKET
        and f["identity"]["checkpoint"] == paired["checkpoints"][arm]
        and f["identity"]["step"] == STEP
        and f["identity"]["arm"] == arm
        and f["identity"]["seed"] == 42,
        "unregistered measurement",
    )
    path = root / "results" / f"iterative-v4-{arm.lower()}-s42"
    check(path.is_dir() and not path.is_symlink(), "wrong reader")
    meta = read(path / f"step-{STEP:06d}.json")
    report = read(path / f"dev-{STEP}.json")
    log = path / "training.jsonl"
    check(log.is_file() and not log.is_symlink(), "missing log")
    with log.open() as handle:
        for i in range(1, STEP + 1):
            line = handle.readline()
            check(line.endswith("\n"), "truncated log")
            last = json.loads(line)
            check(last["step"] == i and last["tokens"] == i * 524288, "wrong step")
    check(
        digest([last, meta, report]) == f["evidence"]
        and report["split"] == "development"
        and report["case_sha256"] == f["panel"]
        and report["span"] == 16384
        and meta["step"] == STEP
        and meta["sha256"] == f["identity"]["checkpoint"],
        "different development evidence",
    )
    return report["rows"]


def run(pilot, root, private):
    paired = read(EVIDENCE / "paired-2048.json", PAIR)
    check(paired["split"] == "development" and paired["step"] == STEP, "wrong split")
    found = documents(pilot)
    labels = None
    evidence = {}
    records = []
    for arm, p in zip(("F1", "F2"), private, strict=True):
        ref = read(EVIDENCE / f"{arm.lower()}-2048.json")
        rows = source(root, arm, ref, paired)
        current = match_documents(found, rows)
        if labels is None:
            first = current
            labels = [classify(x) for x in first]
        else:
            check(
                all(x is y for x, y in zip(first, current, strict=True)),
                "different documents",
            )
        measurements = receipt(p, ref)
        check(summary.describe(measurements) == ref["groups"], "source score mismatch")
        evidence[arm] = ref["receipt"]
        records.append(measurements)
    results = summarize(labels, records)
    for key, group in paired["groups"].items():
        for field in ("mean", "first"):
            est = results[field][key]
            check(
                group["blocks"] == est["blocks"]
                and group["documents"] == est["documents"],
                "changed counts",
            )
            for name in (
                "F1_address",
                "F2_address",
                "F1_remaining",
                "F2_remaining",
                "extra_address",
                "F1_context",
                "F2_context",
            ):
                check(
                    abs(
                        est["effects"][name]["conditional"]
                        - group[field][name]["estimate"]
                    )
                    < 1e-10,
                    "changed scores",
                )
    return dict(
        split="development",
        step=STEP,
        paired=PAIR,
        receipt=evidence,
        implementation=digest(
            [
                sha(p)
                for p in (
                    HERE / "DESIGN.md",
                    HERE / "__init__.py",
                    __file__,
                    summary.__file__,
                    supplement.__file__,
                    control.__file__,
                    index.__file__,
                )
            ]
        ),
        classifications=digest(labels),
        results=results,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("pilot", "root"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--private", nargs=2, type=Path, required=True)
    print(
        json.dumps(
            run(**vars(parser.parse_args())), sort_keys=True, indent=2, allow_nan=False
        )
    )
