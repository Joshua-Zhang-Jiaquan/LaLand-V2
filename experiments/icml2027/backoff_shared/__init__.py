"""Common-text short-key diagnostic. Public bindings need only the standard library."""
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARENT = "1eaeb09b2c068bca45969dbf35ac027b2365cfa9815f042bdcce620632c18e6e"
DESIGN = "4dcd700f5280f9f64296938cd3096357ac93c07cf04501039aef44c04b527c67"
FROZEN = "09d9c73986ba6f179381726b0a00b0423204a621041a01c4d6d6705e7dbc2c2e"
FILES = """shared_stages/paired shared_stages/capture shared_overlay/capture
shared_overlay/run shared_overlay/paired shared_overlay_verify/__init__
shared_text/__init__ shared_text/restart shared_text/reader_restart qwen4b/diagnostic
confirmation_training/binding suffix_cache/index suffix_cache/engine suffix_cache/oracle
copy_path/__init__ copy_path/reference backoff_state/__init__ backoff_state/lookup
backoff_state/reference""".split()

ARMS = ("F1", "F2", "H1", "H2")
READERS = (*ARMS, "Qwen")
RULES = ("base", "posterior", "keyed", "fixed", "adaptive")
PAIRS = dict(gain=("keyed", "adaptive"), tracking=("posterior", "keyed"),
             adaptation=("fixed", "adaptive"))
DOMAINS = ("english", "chinese", "math", "qa")
TOL = 2e-10


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def raw(path):
    require(path.is_file() and not path.is_symlink(), "ordinary file required")
    return path.read_bytes()


def check_file(path, expected):
    data = raw(path)
    require(sha256(data).hexdigest() == expected, "digest mismatch")
    return data


def fingerprint(files):
    return sha256("".join(sha256(raw(p)).hexdigest() for p in files).encode()).hexdigest()


def parent():
    check_file(HERE / "DESIGN.md", DESIGN)
    require(fingerprint(HERE.parent/(k+".py") for k in FILES) == FROZEN,
            "different parent or predictor code")
    return json.loads(check_file(HERE.parent / "shared_stages/evidence/all-11778.json", PARENT))


def header(old):
    code = fingerprint(HERE / (k+".py") for k in ("__init__", "run", "score", "analysis"))
    return dict(version="backoff-shared-v1", parent=PARENT, design=DESIGN, frozen=FROZEN,
                implementation=code, panel=old["panel"], step=11778, seed=42, draws=10000,
                split="development", width=4096, documents=16, targets=4096, bytes=15312,
                units="bits per UTF-8 target byte", method="equal-domain-ratio-of-sums",
                reference="Qwen3.5-4B", primary="keyed minus adaptive", selection=False)


def decision(readers):
    better, worse, open_ = [], [], []
    for name in READERS:
        lo, hi = readers[name]["gain"]["band95"]
        (better if lo > 0 else worse if hi < 0 else open_).append(name)
    return dict(positive=better, negative=worse, unresolved=open_, all_positive=len(better)==5)
