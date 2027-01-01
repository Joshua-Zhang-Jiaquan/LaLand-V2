"""Fixed comparisons for the generated study, usable without torch."""
from hashlib import sha256
import json
from pathlib import Path
import re

from scattered_values import VIEWS, EXPECTED

STUDENTS = ("P1", "P2")
BRANCHES = ("native", "marginal", "joint")
DESIGN = "e54cca85ff82b5fbd8e024a068e31b85c61de8a200e30d1b586b0b54975b0926"
INITIAL = "8bf23319870d7761ca358c8145c964cb2fdb90d5d8e8bb142350119b046df3e4"
LIMIT = 0.00002


def need(value, why):
    if not value:
        raise ValueError(why)


def pin(key):
    return type(key) is str and re.fullmatch("[0-9a-f]{64}", key) is not None


def protocol(arm, branch):
    need(arm in STUDENTS and branch in BRANCHES, "unknown comparison")
    need(sha256(Path(__file__).with_name("DESIGN.md").read_bytes()).hexdigest() == DESIGN,
         "different protocol")
    return dict(design=DESIGN, panel=EXPECTED, arm=arm, branch=branch,
                seed=42, initial=INITIAL, generated=True, credit_hours=0)


def conditions(arm, branch):
    protocol(arm, branch)
    yield from ((v, "intact") for v in VIEWS)
    yield "split", "no_memory"
    if branch != "native":
        yield "split", "off"
    if branch == "joint":
        yield "split", "marginal"
    if arm == "P2":
        yield "split", "no_feedback"


def encode(item):
    return (json.dumps(item, sort_keys=True, allow_nan=False, separators=(",", ":"))+"\n").encode()
