"""First-replica synthetic rules, for diagnostics with the same paired reader."""

import hashlib
import json
from pathlib import Path
from pair_pointer.receipts import MODEL_SHA256
from .gate import METHODS, Rule

RULES_SHA256 = "a312bd2a8f0c233c9698d91f427701b09af6c0f45fdc531a89916bbcd7a70483"


def frozen_rules():
    payload = (Path(__file__).parent / "evidence" / "rules_0.json").read_bytes()
    if hashlib.sha256(payload).hexdigest() != RULES_SHA256:
        raise ValueError("unexpected calibration coefficients")
    config = json.loads(payload)
    names = {name + suffix for suffix in ("", "_expanded") for name in METHODS}
    if config["model"] != MODEL_SHA256 or set(config["rules"]) != names | {"all_complete"}:
        raise ValueError("unexpected paired-reader identity or calibration methods")
    return {key: Rule(**data) for key, data in config["rules"].items()}
