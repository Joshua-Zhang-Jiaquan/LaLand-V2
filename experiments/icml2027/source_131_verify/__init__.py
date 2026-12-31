"""Independent numeric audit of externally committed 131K F2 results."""

from base64 import b64decode
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from .estimates import endpoint, compare, require, difference

ROOT = Path(__file__).resolve().parents[1]
INPUTS = "30a8c01a90638f8b64ab94e5e520a23a3ee39e7cc69afc9b367389bf7c1e9a2d"
SOURCE = "ac23d6e246240a661beb094e4627a3387789c359c2e31c505c7b555ecc10c2ce"
TRAJECTORY = "75291c7de19404aa5b586a41259635770a38e349f14eef69bce3e51679eb6d03"
# Cycle four research identity at 5998721 and its original pre-recovery snapshot.
MODELS = (
    "0460a90e152282b2de75c23db0ebc655e395692b8f08fce91b28aa4a2dfcaa04",
    "a11733dceaa52283e166025077e39f5483e6fe46d05cf91131656d715ad761a6",
)
NAMES = ["bind.json"] + [f"pair-{i:02}.json" for i in range(36)]
STEPS = (10882, 11394)
VARIABLE = {"checkpoint", "profile", "step", "trained", "gate_chains"}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def digest(x):
    return sha(
        json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    )


def pin(x):
    return type(x) is str and re.fullmatch("[0-9a-f]{64}", x) is not None


def unique(entries):
    obj = dict(entries)
    require(len(entries) == len(obj), "duplicate JSON key")
    return obj


def payload(p):
    require(p.is_file() and not p.is_symlink(), "ordinary file required")
    return p.read_bytes()


def load(path, expected):
    raw = payload(Path(path))
    require(pin(expected) and sha(raw) == expected, "wrong report hash")
    return json.loads(raw, object_pairs_hook=unique)


def readers(version):
    files = {p.name: sha(payload(p)) for p in (ROOT / "distant_sums").glob("*.py")}
    return {digest(dict(model=m, torch=version, files=files)) for m in MODELS}


def check_header(header):
    fixed = dict(
        version="source-131-f2-v1",
        split="training",
        not_before=11395,
        seed=42,
        arm="F2",
        scored=131072,
        inputs=INPUTS,
        sources=SOURCE,
        precision="cpu-bf16",
    )
    require(
        type(header) is dict
        and set(header) == set(fixed) | VARIABLE | {"reader", "torch", "numpy"}
        and digest({k: header[k] for k in fixed}) == digest(fixed),
        "wrong reader or protocol",
    )
    step = header["step"]
    require(
        type(step) is int
        and step in STEPS
        and type(header["trained"]) is int
        and header["trained"] == (65536 if step == 10882 else 131072)
        and all(
            type(header[k]) is str and header[k].strip() for k in ("numpy", "torch")
        )
        and header["reader"] in readers(header["torch"])
        and pin(header["checkpoint"])
        and pin(header["profile"]),
        "wrong step or model",
    )
    gates = header["gate_chains"]
    require(
        type(gates) is dict
        and set(gates) == {"F2"}
        and type(gates["F2"]) is list
        and len(gates["F2"]) == 3 + STEPS.index(step)
        and all(map(pin, gates["F2"]))
        and len(set(gates["F2"])) == len(gates["F2"]),
        "invalid gate commitments",
    )


def record(obj, i):
    require(
        type(obj) is dict
        and set(obj) == {"index", "flags", "likelihood", "ordered"}
        and type(obj["index"]) is int
        and obj["index"] == i
        and pin(obj["ordered"])
        and type(obj["likelihood"]) is str
        and len(obj["likelihood"]) == 49152,
        "invalid record header",
    )
    raw = np.frombuffer(b64decode(obj["likelihood"], validate=True), dtype="<f4")
    flags = np.asarray(obj["flags"])
    require(
        raw.size == 9216
        and np.isfinite(raw).all()
        and raw.min() >= 0
        and flags.dtype == np.bool_
        and flags.shape == (2, 7, 8),
        "invalid measurements",
    )
    return raw.reshape(2, 18, 8, 32), flags, obj["ordered"]


def _read(private, report, expected, receipt):
    public = load(report, expected)
    require(
        type(public) is dict
        and set(public) == {"binding", "receipt", "results", "ordered"}
        and pin(receipt)
        and public["receipt"] == receipt,
        "wrong receipt or schema",
    )
    folder = Path(private)
    require(
        folder.is_dir()
        and not folder.is_symlink()
        and {p.name for p in folder.glob("*.json")} == set(NAMES),
        "incomplete archive",
    )
    chain = hashlib.sha256()
    parts = []
    for name in NAMES:
        raw = payload(folder / name)
        chain.update(f"{sha(raw)}  {name}\n".encode())
        parts.append(raw)
    require(chain.hexdigest() == receipt, "changed receipt chain")
    binding = json.loads(parts[0], object_pairs_hook=unique)
    require(digest(binding) == digest(public["binding"]), "changed binding")
    check_header(binding)
    pairs = [
        record(json.loads(raw, object_pairs_hook=unique), i)
        for i, raw in enumerate(parts[1:])
    ]
    values, flags, orders = zip(*pairs, strict=True)
    require(digest(orders) == public["ordered"], "changed ordered addresses")
    result, blocks = endpoint(np.stack(values), np.stack(flags))
    compare(result, public["results"])
    return public, blocks


def _brief(public):
    result = public["results"]
    return dict(
        step=public["binding"]["step"],
        verified_contrasts=90,
        native_both_positive=result["native_both_positive"],
        zero_control=result["zero_control"],
        linear_interpretable=result["linear_interpretable"],
        primary={
            k: result["effects"]["all"][k]
            for k in ("live_length", "live_identity", "linear")
        },
    )


def audit(private, report, expected, receipt):
    """Check one endpoint. Return only case-free claims."""
    return _brief(_read(private, report, expected, receipt)[0])


def trajectory(early, late, path=None, pin=None):
    """Take two (directory, report, SHA-256, receipt) tuples in chronological order."""
    a, x = _read(*early)
    b, y = _read(*late)
    h, g = a["binding"], b["binding"]
    require(
        (h["step"], g["step"]) == STEPS
        and all(h[k] == g[k] for k in set(h) - VARIABLE)
        and h["checkpoint"] != g["checkpoint"]
        and h["profile"] != g["profile"]
        and h["gate_chains"]["F2"] == g["gate_chains"]["F2"][:-1],
        "unmatched endpoints",
    )
    result = difference(x, y, [p["results"]["zero_control"] for p in (a, b)])
    ordered = a["ordered"] == b["ordered"]
    require((path is None) == (pin is None), "trajectory needs path and hash")
    if path is not None:
        check = dict(
            version="source-131-change-v1",
            split="training",
            steps=list(STEPS),
            reports=[early[2], late[2]],
            ordered_agree=ordered,
            implementation=TRAJECTORY,
            results=result,
        )
        compare(check, load(path, pin))
    return dict(
        early=_brief(a),
        late=_brief(b),
        ordered_agree=ordered,
        trajectory_verified=path is not None,
        change=result["effects"],
    )
