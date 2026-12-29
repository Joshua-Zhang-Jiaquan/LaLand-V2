"""Small JSON receipts and a fixed synthetic-only replica for independent replay."""

import hashlib
import json
from pathlib import Path
import torch
from .reader import Relay

STATE = "f69e04757b7048410284c1005464015f5a69ca928ac96f4e8c8aecec9b662e7b"


def fingerprint(model):
    identity = hashlib.sha256()
    for name, v in sorted(model.state_dict().items()):
        identity.update(name.encode())
        identity.update(v.detach().contiguous().numpy().tobytes())
    return identity.hexdigest()


def synthetic_reader():
    """Load the first synthetic replica's small FP32 weights on CPU."""
    path = Path(__file__).parent / "evidence" / "relay_0.json"
    values = json.loads(path.read_text())
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        model = Relay()
        weights = {key: torch.tensor(array, dtype=torch.float32) for key, array in values.items()}
        model.load_state_dict(weights, strict=True)
    if fingerprint(model) != STATE:
        raise ValueError("unexpected synthetic replica")
    return model.eval().requires_grad_(False)


def format_report(data, depth=0):
    # Keep one row per condition for readable diffs.
    if isinstance(data, dict) and any(isinstance(x, (dict, list)) for x in data.values()):
        pad = "  " * depth
        rows = [
            f"{pad}  {json.dumps(str(k))}: {format_report(v,depth+1)}"
            for k, v in sorted(data.items())
        ]
        return "{\n" + ",\n".join(rows) + "\n" + pad + "}"
    return json.dumps(data, sort_keys=True, allow_nan=False)


def publish(path, data):
    with path.open("x") as file:
        file.write(format_report(data) + "\n")
