"""Bind a private S24 worker receipt to public, case-free aggregate measurements."""

from argparse import ArgumentParser, Namespace
from hashlib import sha256
import json
import math
from pathlib import Path
import re

from .check import check, _REPORT

ROOT = Path(__file__).resolve().parents[3]
REPORT = ROOT / "results/icml2027/screens/s24-latent-persistent-s42.json"
CHECKPOINT = "dc51085107a477aafb2b013db4aab4dd1779af6026f9a9fae35cd156ca9ad90c"
DEV = "9f4f4b99b3e0c473610dfd5e3582eeb0320d4706e4b3ed0216a6e86b8f5af5bd"
OBSERVER = "8271427be4b4da2a68c4af4976f552487f3b28b2e3f353ec02b444547d957e46"
CODE = "a6a18054ff597267c6733697a288ba8bbdee336cf71218d066809ad12dcbc501"
RELEASE = "6a8021c88887a08c5846120a54a471663b801f98731eda3354f09de35ce6b4fa"
SPEC = "cdaf3c96fb7b841f49c3f3e1fc661c5fa12aece81508f1abc2a3a3451fa025f7"
IDENTITY = dict(
    arm="s24-latent-persistent-s42",
    protocol="s24-development-seed-replay-v1",
    commit="ebdcad00e9cfa5adfda921433c6fbeea4f4de9b0331c2f70b8ae236fec4689d0",
    release="03e632bba99bb0ea70c31db5d57fa6c1a504a58e439230359cb0aace443c3990",
    source="cab00d6abf8a36d68f363c7fb88fcfd3af318cee89cc9075df4c6f1df498d284",
    checkpoint=CHECKPOINT,
    development=DEV,
    report=_REPORT,
    observer=OBSERVER,
)
RECEIPT = dict(id="score-seed", commit=CODE, release=RELEASE, spec=SPEC)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def raw(obj):
    return (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def pin(obj):
    return sha256(raw(obj)).hexdigest()


def decode(path):
    buf = path.read_bytes()
    obj = json.loads(buf)
    require(raw(obj) == buf, "noncanonical records")
    return obj


def seal(summary):
    return dict(identity=IDENTITY, aggregate_sha256=pin(summary))


def announced(log):
    pins = re.findall(rb'\{"complete_sha256":\s*"([0-9a-f]{64})"\}', log)
    require(len(pins) == 1, "ambiguous completion digest")
    return pins[0].decode()


def accounting(receipt):
    require(
        set(receipt) == set(RECEIPT) | {"telemetry", "attempts", "scheduler_gpu_hours"}
        and all(receipt[k] == v for k, v in RECEIPT.items()),
        "wrong scheduler receipt",
    )
    require(
        type(receipt["attempts"]) is int
        and receipt["attempts"] >= 1
        and type(receipt["scheduler_gpu_hours"]) in (float, int)
        and math.isfinite(receipt["scheduler_gpu_hours"])
        and receipt["scheduler_gpu_hours"] > 0,
        "unverified billing",
    )
    t = receipt["telemetry"]
    require(
        set(t)
        == {
            "samples_per_gpu",
            "mean_util_pct",
            "min_gpu_mean_util_pct",
            "mean_board_gib",
            "mean_memory_fraction",
            "min_gpu_mean_memory_fraction",
            "mean_power_w",
        }
        and all(type(x) in (int, float) and math.isfinite(x) and x >= 0 for x in t.values())
        and type(t["samples_per_gpu"]) is int
        and t["samples_per_gpu"] >= 1
        and t["min_gpu_mean_memory_fraction"] <= t["mean_memory_fraction"] <= 1
        and t["min_gpu_mean_util_pct"] <= t["mean_util_pct"] <= 100
        and t["mean_power_w"] < 2000,
        "invalid scheduler telemetry",
    )


def audit(record, complete):
    require(set(record) == {"diagnostic", "receipt", "complete_sha256"}, "changed packet")
    summary = record["diagnostic"]
    require(pin(seal(summary)) == record["complete_sha256"] == complete, "unmatched publication")
    accounting(record["receipt"])
    anchor = decode(REPORT)
    require(pin(anchor) == _REPORT and anchor["checkpoint"] == CHECKPOINT, "changed S24 endpoint")
    return check(summary, anchor)


def export(private, complete):
    from ops import controller as ops, report
    from seed_dev import verify

    require(
        private.is_absolute() and private.resolve() == private and not private.is_relative_to(ROOT),
        "private directory required",
    )
    out, spec, receipt = report.attempt(private, "score-seed")
    accounting(receipt)
    require(pin(spec) == SPEC and out.is_dir() and out == out.resolve(), "unexpected output")
    runs = sorted((private / "ledger/score-seed").glob("*/request.json"))
    work = runs[-1].parent
    observed = announced((work / "worker.log").read_bytes())
    manifest = decode(work / "manifest.json")
    checkpoint = "results/s24-latent-persistent-s42/step-000512.pt"
    require(
        observed == complete
        and manifest["inputs"] == {checkpoint: CHECKPOINT}
        and ops.digest(private / checkpoint) == CHECKPOINT
        and ops.seed_inputs(private, manifest["inputs"])
        == manifest["seed_inputs"]
        == dict(development=DEV, report=_REPORT),
        "different diagnostic inputs",
    )
    args = Namespace(out=out, sha256=CHECKPOINT, dev_sha256=DEV, report_sha256=_REPORT)
    require(verify.identity(args) == IDENTITY, "changed observer")
    summary = verify.verify(args, observed)
    require(
        decode(out / "complete.json") == seal(summary)
        and decode(out / "aggregate.json") == summary,
        "changed worker record",
    )
    record = dict(diagnostic=summary, receipt=receipt, complete_sha256=observed)
    audit(record, complete)
    return record


def main():
    cli = ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--complete", required=True)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--private", type=Path)
    mode.add_argument("--verify", type=Path)
    cli.add_argument("--out", type=Path)
    a = cli.parse_args()
    require(
        re.fullmatch("[0-9a-f]{64}", a.complete) and bool(a.private) == bool(a.out), "wrong mode"
    )
    if a.private:
        from ops.controller import save

        record = export(a.private, a.complete)
        save(a.out, record, exclusive=True)
        require(decode(a.out) == record, "changed output")
    else:
        record = decode(a.verify)
    print(json.dumps(audit(record, a.complete), sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
