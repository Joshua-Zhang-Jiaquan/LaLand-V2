"""Replay the external allocation, four producer envelopes and unchanged pair."""

from dataclasses import dataclass
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

from confirmation_ops import ledger
from confirmation_ops.mission import confined, hardware
from confirmation_training import registration
from data import check
from long_training import contract as c
from ops import controller as ops
from transfer_qualify import protocol as producer
from transfer_training import registration as transfer

from . import protocol as p, store

PREFIX = "experiments/icml2027/transfer_ops"


def imports(root, entries, groups):
    """Check the modules actually imported by the controller or worker."""
    allowed = set(groups) | {
        "confirmation_ops",
        "confirmation_training",
        "confirmation_qualify",
        "selection_proof",
    }
    for name, module in tuple(sys.modules.items()):
        parts = name.split(".")
        if parts[0] not in allowed or "tests" in parts or not getattr(module, "__file__", None):
            continue
        path = Path(module.__file__).resolve()
        check(
            path.is_relative_to(root / "experiments/icml2027" / parts[0])
            and entries.get(str(path.relative_to(root))) == ops.digest(path),
            "mixed operational imports",
        )


def release(private, commit, *, worker=False):
    """Re-use a prepublished archive only. Verify Git ancestry on the controller."""
    src, pin = ledger.release(private, commit)
    entries = {
        k: v
        for v, k in (
            line.split("  ", 1) for line in (src / "files.sha256").read_text().splitlines()
        )
    }
    if worker:
        check(src == ops.REPO, "not the approved worker archive")
    else:
        head = ops.git("ls-remote", "--heads", "origin", "refs/heads/" + ops.BRANCH).split()[0]
        ops.git("merge-base", "--is-ancestor", commit, head)
        ledger.verify_tree(src, commit, entries)
    for name, v in entries.items():
        check(ops.digest(confined(src, name, file=True)) == v, "changed archive bytes")
    groups = (
        "transfer_ops",
        "transfer_qualify",
        "transfer_training",
        "transfer_readiness",
        "claim_audit",
        "costing",
        "dispatch_guard",
        "ops",
    )
    imports(ops.REPO, entries, groups)
    for name in groups:
        folder = ops.REPO / "experiments/icml2027" / name
        local = {
            str(x.relative_to(ops.REPO)): ops.digest(x)
            for x in folder.iterdir()
            if x.suffix in (".py", ".sh")
        }
        check(
            local
            and local
            == {
                k: v
                for k, v in entries.items()
                if k.startswith("experiments/icml2027/" + name + "/")
                and k.endswith((".py", ".sh"))
            },
            "mixed transfer operations source",
        )
    check(PREFIX + "/worker.sh" in entries, "missing transfer launcher")
    return src, pin


def calibrated(auth, packet, lock, permit):
    """Rebuild the transfer roster from the producer's original confirmed pair."""
    pins = transfer.Pins(**auth["pins"])
    prior = registration.Registration(**permit["registration"])
    check(
        permit["decision_sha256"] == pins.handoff
        and permit["handoff"] == packet["handoff"]
        and permit["review"] == packet["review"]
        and permit["producer_sha256"] == pins.producer
        and packet["release"]["release_sha256"] == auth["release"]
        and packet["release"]["commit"] == auth["commit"],
        "wrong reviewed confirmation or release",
    )
    return transfer.Registration(prior, packet, pins, lock, auth["approved"]).verify()


def registered(private, auth):
    return calibrated(
        auth,
        p.pinned(private, auth["pins"]["expected"]),
        p.pinned(private, auth["approved"]),
        p.pinned(private, auth["calibration_permit"]),
    )


def replay(src, root, permit, pin, records, expected):
    """The producer expects the original mounted archive and scratch root, never a Git checkout."""
    args = [
        sys.executable,
        "-B",
        "-m",
        "transfer_qualify",
        "verify",
        "--root",
        str(root),
        "--permit",
        str(permit),
        "--permit-sha256",
        pin,
        "--calibration-sha256",
        expected,
    ]
    for slot in producer.SLOTS:
        args.extend(["--" + slot, records[slot]])
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        PYTHONNOUSERSITE="1",
        HF_HUB_OFFLINE="1",
        PYTHONPATH=os.pathsep.join(
            map(str, (src / "experiments/icml2027", src / "experiments/hl-block200", src))
        ),
    )
    # Serialize controller and worker replays. The producer owns a nonblocking
    # scratch lock and can otherwise reject two simultaneous honest readers.
    with permit.open("rb") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        result = subprocess.run(
            args, cwd=src, env=env, capture_output=True, text=True, timeout=300
        )
    check(result.returncode == 0, "calibration replay failed")
    return json.loads(result.stdout)


@dataclass(frozen=True)
class Campaign:
    private: Path
    src: Path
    template: dict
    approval: str
    auth: dict
    reservation: dict
    grant: producer.Grant
    scratch: Path
    roster: object
    pilot: Path | None = None

    @classmethod
    def load(cls, private, src, release_pin, template, approval, *, pilot=None):
        a = p.designation(p.pinned(private, approval), approval, src.name, release_pin, template)
        if a["kind"] == p.PAIR:
            initial = a["calibration_approval"]
            old = p.designation(
                p.pinned(private, initial), initial, src.name, release_pin, template
            )
            check(
                old["kind"] == p.PROFILE and all(old[k] == a[k] for k in p.COMMON - {"kind"}),
                "different calibration approval",
            )
        hardware(private, release_pin, a["hardware"])
        settings = p.pinned(private, a["allocation"])
        check(c.is_hash(settings["scratch_id"]), "bad private calibration root")
        root = p.owner(
            confined(private, "transfer", "calibration", settings["scratch_id"]), folder=True
        )
        permit = p.pinned(private, a["calibration_permit"])
        p.reservation(settings, a, permit, root)
        check(
            permit["protocol"] == producer.PERMIT
            and set(permit)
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
            and all(permit[k] == v for k, v in producer.software().items()),
            "changed producer",
        )
        arms = producer.reviewed_pair(
            permit["registration"], permit["review"], permit["handoff"], permit["decision_sha256"]
        )
        check(
            {k: v["run_id"] for k, v in arms.items()} == settings["runs"], "alternate model names"
        )
        grant = producer.Grant(
            a["calibration_permit"],
            release_pin,
            permit["producer_sha256"],
            permit["decision_sha256"],
            permit["window"],
            arms,
        )
        roster = registered(private, a) if a["kind"] == p.PAIR else None
        result = cls(private, src, template, approval, a, settings, grant, root, roster, pilot)
        if "output_store" in a:
            # Check on the controller and worker, before any rank can create a stage.
            store.pair_root(private, approval, a, pilot=pilot, src=src)
        return result

    @property
    def root(self):
        return store.pair_root(
            self.private, self.approval, self.auth, pilot=self.pilot, src=self.src
        )

    def completed(self, witness, *, expected):
        """Verify the registered paths using the same storage decision as the trainer."""
        from transfer_training import receipts

        check(self.roster is not None, "no registered pair")
        return receipts.completed(self.roster, self.root, witness, expected=expected)

    @property
    def bounds(self):
        return self.reservation["window"] if self.roster is None else self.auth["window"]

    @property
    def calibration_id(self):
        return self.auth.get("calibration_approval", self.approval)

    def confirm(self, records, spent):
        check(
            set(records) == set(producer.SLOTS)
            and self.roster is not None
            and abs(
                spent * 8 / p.HOUR - self.roster.lock["resource_envelope"]["prior_transfer_hours"]
            )
            <= 1e-8,
            "different calibration bill",
        )
        pin = self.auth["calibration_permit"]
        target = self.auth["pins"]["calibration"]
        proof = replay(
            self.src, self.scratch, p.artifact(self.private, pin), pin, records, target
        )
        check(
            proof["verified"] is True
            and proof["calibration_sha256"] == target
            and proof["permit_sha256"] == pin
            and proof["training_authorized"] is False
            and proof["scheduling_authorized"] is False
            and c.digest(proof["aggregate"]) == c.digest(self.roster.lock["calibration"]),
            "wrong independent calibration proof",
        )
