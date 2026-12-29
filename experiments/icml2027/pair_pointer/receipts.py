"""Verify both frozen blocks before any evaluation."""

import hashlib
import json
from pathlib import Path

import torch
from chain_pointer.receipts import fingerprint, STATE
from .reader import Companion

DELTA_SHA256 = "208a2084d85f3b90027bf112264c86f2099c6b2153e28484a46c9e99aa4540fe"
MODEL_SHA256 = "c7c7a427f9b6f6a304c2da45e0621eb9121da1854e5c3fddfc6b9f4e4c6066b1"


def frozen_reader():
    """Load the predesignated synthetic replica on CPU. No calibration inputs."""
    data = (Path(__file__).parent / "evidence" / "paired_0.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != DELTA_SHA256:
        raise ValueError("unexpected synthetic adjustment")
    values = json.loads(data)
    with torch.device("cpu"):
        model = Companion()
        if fingerprint(model.source) != STATE:
            raise ValueError("unexpected source reader")
        expected = {k for k, p in model.named_parameters() if p.requires_grad}
        if set(values) != expected:
            raise ValueError("synthetic parameter set mismatch")
        state = model.state_dict()
        state.update({k: torch.tensor(v, dtype=torch.float32) for k, v in values.items()})
        model.load_state_dict(state, strict=True)
    if fingerprint(model) != MODEL_SHA256:
        raise ValueError("unexpected paired reader")
    return model.eval().requires_grad_(False)
