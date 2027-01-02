"""Causal trust in the distant component of the calibrated reader. Public schema."""

from hashlib import sha256
import json
from pathlib import Path

from short_report_262 import require

HERE = Path(__file__).resolve().parent
PLAN = "b02024603f020a58ae6cae586cef364ed413574b9bc86faf1194df7488efcb32"
PIN = {
    "calibrated_cache": "f2f49014a4770d95ebe93e77769615b147dc41bf91c1f8d18573968eb5add947",
    "archive_calibration": "cb3ee225a275df0bdd34c63510c8503d510776598cdd823d7b0637acc35364ff",
    "remote_value": "d7900eaf359cb9852b17acb4992ae0035baeda93d4a74827def2a72a30137704",
    "remote_abstain": "74c1f6ad71401c699e52aa0b1a8eb93d0a57fc448d3737dd84c286f59ba1d840",
}
DOMAINS = ("english", "chinese", "math", "qa")
SCOPES = {"ordinary": (16384, 12288, 30, DOMAINS), "packed": (524288, 258048, 10, DOMAINS[:2])}
ARMS = ("keep", "return", "half", "pooled", "split", "switch", "safe")
VIEWS = ("intact", "exchange")
GATES = ("exact", "short")
LEVELS = (*ARMS, "recent", "native", *("exchange_" + a for a in ARMS))
DIFFS = tuple((n, "safe") for n in ARMS[:-1] + ("recent", "exchange_safe", "native")) + (
    ("exchange_keep", "exchange_safe"),)
TOL = 2.e-10
SEED = 42
DRAWS = 10000


def wire(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def stamp(path):
    return sha256(path.read_bytes()).hexdigest()


def parent(name, replay=None):
    p = HERE.parent / name / "result.json"
    b = p.read_bytes()
    require(sha256(b).hexdigest() == PIN[name], "wrong parent result")
    data = json.loads(b)
    if replay is not None:
        require(wire(replay) == b and data == replay, "replay failed for " + name)
    return data


def header(panel):
    width, opening, pairs, groups = SCOPES[panel]
    require(stamp(HERE / "DESIGN.md") == PLAN, "changed vote state design")
    modules = ("__init__", "filter", "observe", "reference", "run", "stats", "report")
    files = [HERE / (name + ".py") for name in modules]
    files += [HERE.parent / name for name in ("calibrated_cache/__init__.py",
                                              "remote_abstain/shares.py")]
    parents = ("calibrated_cache",) if panel == "ordinary" else tuple(PIN)[1:]
    return dict(version="vote-trust-v1", panel=panel, model="F2", step=11778,
                pairs=pairs * len(groups), domains=list(groups), seed=SEED, draws=DRAWS,
                targets=2 * len(groups) * pairs * 256, width=width, opening=opening,
                minimum_lag=width - 255 - opening, numpy="1.26.4", design=PLAN,
                parents={name: PIN[name] for name in parents},
                implementation=sha256(wire([stamp(p) for p in files])).hexdigest())


def decisions(effects):
    def positive(name):
        r = effects[name]
        return r["scale"] > 0. and r["band"][0] > 0.
    gain = all(positive(k) for k in ("keep", "return", "half", "pooled"))
    return dict(trust=gain and effects["keep"]["mean"] >= .002,
                history=positive("recent") and positive("exchange_safe"))
