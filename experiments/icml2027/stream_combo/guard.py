"""Pin the prior CPU reference and implementation behind the generated comparison."""

from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parents[1]
PREVIOUS = HERE.parent / "route_replay/ddp.json"
REFERENCE = "ca107096a75e766e1d9cd7a386bbf51dbc1b7e6f584d08414adc7243346562b6"
DESIGN = "c8b30202da6910abc4c811e654ac172251c617ca29504aa36ae81af7f4e344dd"
REQUIRED = (
    "stream_combo/worker.py",
    "stream_combo/study.py",
    "stream_combo/runtime.py",
    "stream_combo/guard.py",
    "route_replay/ddp.py",
    "route_replay/runtime.py",
    "route_replay/plan.py",
    "stream_cast/candidate.py",
    "projection_grad/candidate.py",
    "training/train.py",
    "stream_update/state.py",
    "transfer_qualify/fixture.py",
    "architecture/network.py",
    "architecture/lexical.py",
    "architecture/vocabulary.py",
)


def need(flag, why):
    if not flag:
        raise ValueError(why)


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def digest(obj):
    return sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def prior():
    raw = PREVIOUS.read_bytes()
    need(
        sha256(raw).hexdigest() == REFERENCE and sha(HERE / "DESIGN.md") == DESIGN,
        "changed design or prior evidence",
    )
    return json.loads(raw)


def sources(keys):
    need(
        all(
            isinstance(k, str)
            and k.endswith(".py")
            and k.startswith(("icml2027/", "hl-block200/"))
            and (EXPERIMENTS / k).resolve() == EXPERIMENTS / k
            and ".." not in Path(k).parts
            for k in keys
        )
        and all("icml2027/" + k in keys for k in REQUIRED)
        and {"hl-block200/model.py", "hl-block200/data.py"}.issubset(keys),
        "missing or invalid research source",
    )
    files = {k: sha(EXPERIMENTS / k) for k in sorted(keys)}
    need(
        files["icml2027/route_replay/ddp.py"]
        == "8f37eff2abec0a2754057b60ef430712bd6898cb8636dd4519bfa082a68ed59e",
        "reference runner changed",
    )
    return files
