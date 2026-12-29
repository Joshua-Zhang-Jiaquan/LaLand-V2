"""External case-free handoff, independent software commitments and fixed workload."""

from dataclasses import dataclass
from pathlib import Path
import math
import sys

from confirmation_training import registration
from data import check, sha
from long_training import contract as c
from transfer_readiness import capacity, evidence, protocol as readiness

from . import fixture

WORLD = 8
ROLES = ("candidate", "control")
MODES = ("packed", "stream")
SLOTS = tuple(f"{role}-{mode}" for role in ROLES for mode in MODES)
VERSION = "transfer-path-v1"
PERMIT = "transfer-profile-permit-v1"
RECEIPT = "transfer-profile-receipt-v1"
MARGIN = 180
INPUT = "4f22c201a1468b8c597564d42284ced1fd32a0d2cf35f8fa0280eea15d120354"
FILES = ("__init__", "__main__", "protocol", "fixture", "scratch", "worker", "verify")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MAX_RECORD = 32 * 2**20


def source_files():
    files = {}
    for here in (HERE, Path(readiness.__file__).resolve().parent):
        if here == HERE:
            check(
                sorted(p.stem for p in here.glob("*.py")) == sorted(FILES),
                "unexpected producer files",
            )
        for path in sorted(here.glob("*.py")):
            check(path.resolve() == path and path.is_file(), "redirected calibration source")
            files[str(Path("experiments/icml2027") / here.name / path.name)] = sha(path)
    return files


def sources():
    return c.digest(source_files())


def software():
    check(registration.sources() == readiness.RUNTIME, "changed confirmation runtime")
    check(fixture.identity() == INPUT, "changed clean trajectory or schedule")
    return dict(producer_sha256=sources(), runtime_sha256=readiness.RUNTIME, input_sha256=INPUT)


def release(pin, *, assemble):
    """Require one deployed archive for launch and independent offline assembly."""
    path = ROOT / "files.sha256"
    check(
        c.is_hash(pin) and path.resolve() == path and path.is_file() and sha(path) == pin,
        "missing independently pinned archive",
    )
    manifest = path.read_text()
    registration.manifest(dict(manifest=manifest, release_sha256=pin))
    files = {k: v for v, k in (row.split("  ", 1) for row in manifest.splitlines())}
    for name, value in source_files().items():
        check(files.get(name) == value, "producer bytes absent from the approved archive")
    if assemble:
        from transfer_training import calibration

        check(
            Path(calibration.__file__).resolve()
            == HERE.parent / "transfer_training/calibration.py",
            "mixed consumer",
        )
    from transfer_training import registration as transfer

    check(
        all(files.get(k) == v for k, v in transfer.files().items()), "wrong transfer dependencies"
    )
    roots = (
        "transfer_qualify",
        "transfer_readiness",
        "transfer_training",
        "claim_audit",
        "costing",
    )
    for package in roots:
        directory = HERE.parent / package
        entries = {str(file.relative_to(ROOT)): sha(file) for file in directory.glob("*.py")}
        prefix = str(directory.relative_to(ROOT)) + "/"
        expected = {
            name: value
            for name, value in files.items()
            if name.startswith(prefix) and name.endswith(".py")
        }
        check(entries and entries == expected, "incomplete transfer source manifest")
    for key, module in tuple(sys.modules.items()):
        if key.split(".")[0] not in roots or "tests" in key.split("."):
            continue
        filename = getattr(module, "__file__", None)
        if filename:
            file = Path(filename).resolve()
            check(
                file.is_relative_to(ROOT) and files.get(str(file.relative_to(ROOT))) == sha(file),
                "mixed calibration checkout",
            )
    check(
        Path(registration.__file__).resolve().parent == HERE.parent / "confirmation_training",
        "mixed confirmation checkout",
    )
    # Every Python dependency in this archive is checked against the external
    # manifest, including support packages outside the confirmation digest.
    for name, value in files.items():
        if name.endswith(".py"):
            p = ROOT / name
            check(
                p.resolve() == p and p.is_file() and sha(p) == value,
                "release Python source mismatch",
            )


def read_pin(path, pin):
    check(
        path.is_absolute()
        and path.resolve() == path
        and path.is_file()
        and 0 < path.stat().st_size <= MAX_RECORD,
        "invalid external record path",
    )
    return c.checked_plan(path, pin)


def reviewed_pair(record, review, handoff, decision):
    """Use the real registered pair. No caller-supplied model name or clock target."""
    reg = registration.Registration(**record)
    arms = readiness._registered(reg)
    check(
        set(handoff)
        == {"protocol", "selection", "approved_for_transfer", "stage", "transfer", "review_sha256"}
        and c.is_hash(decision)
        and c.digest(handoff) == decision
        and handoff["stage"] == "confirmation"
        and handoff["approved_for_transfer"] is True
        and handoff["selection"] == reg.lock["selection"] == reg.packet["intent"]["selection"]
        and handoff["transfer"] == {k: arms[k]["transfer_variant"] for k in ROLES}
        and capacity.pair(arms)["parameter_gate"],
        "missing or mismatched transfer decision",
    )
    evidence.verify(reg, review, handoff)
    return arms


def check_window(window, root):
    check(
        set(window)
        == {"not_before", "not_after", "path_seconds", "scratch_sha256", "allocation_sha256"}
        and all(type(window[k]) is int for k in ("not_before", "not_after", "path_seconds"))
        and 0 < window["not_before"] < window["not_after"]
        and window["not_after"] - window["not_before"] > MARGIN
        and window["path_seconds"] > MARGIN
        and c.is_hash(window["allocation_sha256"])
        and root.is_absolute()
        and root.resolve() == root
        and not root.is_relative_to(ROOT)
        and window["scratch_sha256"] == c.digest(str(root)),
        "wrong reservation, deadline or private root",
    )


@dataclass(frozen=True)
class Grant:
    pin: str
    release_sha256: str
    producer_sha256: str
    decision_sha256: str
    window: dict
    arms: dict

    def common(self):
        return dict(
            release_sha256=self.release_sha256,
            producer_sha256=self.producer_sha256,
            runtime_sha256=readiness.RUNTIME,
            world=WORLD,
            backend="nccl",
            precision="bf16",
        )

    def deadline(self, started):
        check(
            type(started) in (int, float)
            and math.isfinite(started)
            and started >= self.window["not_before"],
            "before reservation",
        )
        deadline = min(started + self.window["path_seconds"], self.window["not_after"])
        check(deadline - started > MARGIN, "outside reservation")
        return deadline


def load(path, pin, root, *, assemble):
    permit = read_pin(path, pin)
    check(
        set(permit)
        == {
            "protocol",
            "registration",
            "review",
            "handoff",
            "decision_sha256",
            "window",
            "release_sha256",
            "producer_sha256",
            "runtime_sha256",
            "input_sha256",
        }
        and permit["protocol"] == PERMIT,
        "wrong calibration-only permit",
    )
    check_window(permit["window"], root)
    release(permit["release_sha256"], assemble=assemble)
    check(all(permit[k] == v for k, v in software().items()), "unapproved producer or inputs")
    arms = reviewed_pair(
        permit["registration"], permit["review"], permit["handoff"], permit["decision_sha256"]
    )
    return Grant(
        pin,
        permit["release_sha256"],
        permit["producer_sha256"],
        permit["decision_sha256"],
        permit["window"],
        arms,
    )


def label(arm):
    return dict(
        run_id=arm["run_id"],
        variant=arm["transfer_variant"],
        config_sha256=arm["config_sha256"],
        teacher_sha256=arm["teacher"],
    )


def slot(role, mode):
    check(role in ROLES and mode in MODES, "one reviewed arm and one path")
    return f"{role}-{mode}"


def device(d, rank):
    check(
        set(d) == {"rank", "device", "capability", "total_bytes"}
        and type(d["rank"]) is int
        and d["rank"] == rank
        and type(d["device"]) is str
        and "H100" in d["device"]
        and "MIG" not in d["device"]
        and d["capability"] == [9, 0]
        and all(type(x) is int for x in d["capability"])
        and type(d["total_bytes"]) is int
        and 75 * 2**30 <= d["total_bytes"] <= 81 * 2**30,
        "require eight full H100 80GB devices",
    )
