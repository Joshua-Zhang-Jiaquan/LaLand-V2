"""Rehearse only the combined mask and target plan on generated CPU data."""

from hashlib import sha256
from pathlib import Path
from outer_ddp import source_digest

ARMS = ("F1", "F2", "H1", "H2")
MODES = ("cast", "both")
DESIGN = "61e467596b4b6e2ec2fe98968e360a4a20a0163ec1902e64af928de88e71f5cd"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def source():
    root = Path(__file__).resolve().parent.parent
    check(
        sha256((root / "joint_ddp/DESIGN.md").read_bytes()).hexdigest() == DESIGN,
        "plan drift",
    )
    h = sha256(bytes.fromhex(source_digest()))
    for name in (
        "joint_ddp/__init__.py",
        "joint_ddp/__main__.py",
        "joint_ddp/worker.py",
        "outer_ddp/worker.py",
        "outer_ddp/__init__.py",
        "decoder_layout/model.py",
        "target_offsets/__init__.py",
        "target_offsets/model.py",
        "stream_joint/__init__.py",
        "stream_joint/model.py",
    ):
        h.update(sha256((root / name).read_bytes()).digest())
    return h.hexdigest()
