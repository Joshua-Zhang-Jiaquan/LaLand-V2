"""Case-free generated cycle-four replay checks on two local Gloo ranks."""

from hashlib import sha256
from pathlib import Path

from joint_ddp import source as joint_source
from outer_clip import source_digest as clip_source
from outer_ddp import WIDTHS, require

ARMS = ("F2", "H2")
CELLS = ("native", "bypass", "combined")


def source():
    root = Path(__file__).resolve().parent.parent
    h = sha256(bytes.fromhex(joint_source() + clip_source()))
    for name in (
        "replay_distributed/__init__.py",
        "replay_distributed/__main__.py",
        "replay_distributed/worker.py",
        "replay_budget/__init__.py",
        "replay_budget/audit.py",
        "architecture/vocabulary.py",
        "cycle_four/campaign.py",
        "cycle_four/replay.py",
        "confirmation_training/binding.py",
        "stream_joint/audit.py",
    ):
        h.update(sha256((root / name).read_bytes()).digest())
    return h.hexdigest()


def guard(count, *, starting):
    require(type(count) is int and count > 0, "invalid anonymous memory counter")
    if starting:
        require(count < 10_750_000_000, "insufficient starting headroom")
    require(count <= 13_450_000_000, "anonymous memory ceiling exceeded")
    return count
