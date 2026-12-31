"""Offline receipts for ordinary saves in two long-context stages."""

from hashlib import sha256
from itertools import islice
import math
from pathlib import Path
import sys

import boundary_snapshot as boundary
from boundary_snapshot.report import verify
from restart_audit import ARMS, check, digest, file_hash
from restart_audit.payloads import folder
from width_checks import _number, _parse, _point, _profile, _summary_matches

from ._text import text

__all__ = ["inspect", "text"]
_PUBLIC = boundary.HERE / "evidence"
_PROFILES = {11008: 11002, 11136: 11002, 11264: 11002, 11392: 11002, 11520: 11514, 11648: 11514}


def _segment(log, first, step):
    """Ignore later updates, including a partially written unrelated next line."""
    boundary.signature(log)
    with log.open("rb") as f:
        lines = list(islice(f, first - 1, step))
    check(
        len(lines) == step - first + 1 and all(line.endswith(b"\n") for line in lines),
        "truncated training history",
    )
    return lines


def _training(out, step, receipt, profile, meta, dev):
    at = receipt["step"]
    stage, part = boundary.STOPS[at]
    lines = _segment(out / "training.jsonl", part.start, step)
    check(
        sha256(b"".join(lines[:120])).hexdigest() == receipt["updates_sha256"],
        "changed profile training history",
    )
    rows = {i: _parse(line) for i, line in enumerate(lines, part.start)}
    sample = list(rows.values())[:120]
    _summary_matches(receipt["interval"], boundary.stats(sample, part.start - 1, at))
    _profile(out, rows, stage, part.start, part.width)
    check(
        rows[at]["hours"] == profile["hours"] == receipt["cumulative_trainer_gpu_hours"]
        and rows[at]["dev"] == receipt["development_nll"]
        and rows[at]["dev_metric"] == "causal",
        "unlinked profile scores",
    )
    for i in range(at + 1, step + 1):
        row = rows[i]
        shape = [row[k] for k in ("step", "tokens", "stage", "batch", "width")]
        check(
            digest(shape) == digest([i, boundary.positions(i), stage, 16, part.width])
            and all(
                _number(row[k])
                for k in ("hours", "seconds", "throughput", "grad", "objective", "lr")
            )
            and row["hours"] > rows[i - 1]["hours"]
            and row["seconds"] > 0
            and math.isclose(row["seconds"] * row["throughput"], 16 * part.width, rel_tol=1e-9),
            "unlinked training update",
        )
        if i % 128 == 0:
            check(
                row["dev_metric"] == "causal" and _number(row["dev"]) and row["dev"] >= 0,
                "wrong ordinary update metric",
            )
        else:
            check("dev" not in row and "dev_metric" not in row, "unexpected evaluation")
    check(
        rows[step]["hours"] == meta["hours"] == dev["hours"] and rows[step]["dev"] == dev["causal"],
        "unlinked development endpoint",
    )
    return lines


def _size(path, pin, prior):
    try:
        path.lstat()
    except FileNotFoundError:
        check(isinstance(prior, dict), "payload missing without prior observation")
        size = prior.get("size")
        check(type(size) is int and size > 0, "invalid prior size")
        return size, True
    return boundary.verify_payload(path, pin), False


def inspect(root: Path, arm: str, step: int, prior=None):
    """Bind one ordinary checkpoint to its public profile and private evidence."""
    check(
        type(arm) is str and arm in ARMS and type(step) is int and step in _PROFILES,
        "unknown reader or ordinary save",
    )
    at = _PROFILES[step]
    stage, part = boundary.STOPS[at]
    out = folder(root, arm).absolute()
    check(out.resolve(strict=True) == out, "redirected result directory")
    seals = {}

    def load(path, expected=None):
        boundary.signature(path)
        raw = path.read_bytes()
        key = seals[path] = sha256(raw).hexdigest()
        check(expected is None or key == expected, "changed public profile evidence")
        return _parse(raw)

    receipt = load(_PUBLIC / f"{arm}-{at}.json")
    verify(receipt)
    check((receipt["step"], receipt["arm"]) == (at, arm), "wrong public profile")
    pins = receipt["sidecars"]
    before = load(out / f"step-{part.start-1:06d}.json", pins["previous"])
    profile = load(out / f"step-{at:06d}.json", pins["current"])
    anchor = load(out / f"dev-{at}.json", pins["development"])
    summary = load(out / f"profile-{part.width}.json", pins["profile"])
    replay = load(out / f"replay-{part.width}.json", pins["replay"])
    boundary.validate_sidecars(
        arm, at, receipt["checkpoint"], before, profile, anchor, summary, replay
    )
    check(
        before["sha256"] == receipt["previous_checkpoint"]
        and anchor["causal"] == receipt["development_nll"]
        and profile["replays"].keys() == {str(i) for i in range(stage + 1)},
        "wrong profile identity",
    )

    binary = out / f"step-{step:06d}.pt"
    side = binary.with_suffix(".json")
    packet = out / f"dev-{step}.json"
    meta, dev = load(side), load(packet)
    # _point applies the original run identity and cumulative packet inventory
    # with the immutable profile as reference, independent of later run.json.
    checked = _point(out, profile, step, boundary.positions(step))
    check(
        digest(checked) == digest(meta)
        and not meta.get("blocked")
        and meta["sha256"] not in (profile["sha256"], before["sha256"])
        and profile["data"].items() <= meta["data"].items()
        and all(digest(meta[k]) == digest(profile[k]) for k in ("pins", "cost_steps", "replays"))
        and step not in meta["pins"],
        "changed checkpoint lineage",
    )
    text(dev, anchor)
    lines = _training(out, step, receipt, profile, meta, dev)
    size, rotated = _size(binary, meta["sha256"], prior)
    result = dict(
        arm=arm,
        step=step,
        size=size,
        sha256=meta["sha256"],
        sidecar=seals[side],
        dev=seals[packet],
        positions=meta["tokens"],
        nll=dev["causal"],
    )
    check(prior is None or digest(prior) == digest(result), "previous observation mismatch")
    check(
        _segment(out / "training.jsonl", part.start, step) == lines
        and all(file_hash(path) == pin for path, pin in seals.items()),
        "evidence changed during inspection",
    )
    if rotated:
        print(
            arm, step, "payload rotated, checking previously observed receipt only", file=sys.stderr
        )
    return result
