"""One additional component diagnostic. This module cannot create scheduler work."""
from types import FunctionType

from generated_device import allocation as original, release
from stable_device import allocation as repeated
from .entry import RID, raw as digest, require

FINAL = original.FINAL
SLOT = RID+"/001"
ENTRY = "experiments/icml2027/unit_device/entry.py"
CHECK = release.CHECK


def materialize(repo, root, commit, tree, *, expected):
    info = release.materialize(repo, root, commit, tree, expected=expected)
    p = root/commit/ENTRY
    require(p.resolve(strict=True) == p and p.is_file(), "missing component launcher")
    return dict(info, entry=digest(p))


def scope(raw, *, prior, recheck, timing, ticks, final, qr7, now, external, diagnostic=None):
    require(type(raw) is dict and type(raw.get("states")) is dict, "missing inventory")
    states = raw["states"]
    repeated._paid(states, original.SLOT, prior, first=True)
    repeated._paid(states, repeated.SLOT, recheck, first=False)
    require(not any(type(k) is str and k.startswith("sustained-d2-131k-s42/") for k in states),
            "unexpected timing run on failed release")
    require(abs(states[repeated.SLOT]["hours"] - 541*8/3600) <= 5e-6
            and type(ticks) is int and 0 < ticks <= 120*60_000 and original._name(timing)
            and [k for k in states if type(k) is str and k.startswith(repeated.TIMED+"/")]
            == [repeated.SPEED], "unexpected or missing timing attempt")
    item = states[repeated.SPEED]
    require(type(item) is dict and item.get("id") == timing
            and item.get("status") == "job_succeeded"
            and type(item.get("hours")) in (float, int) and item["hours"] > 0
            and abs(item["hours"] - ticks*8/3_600_000) <= 5e-6, "changed timing charge")
    f = original.scope
    require(not f.__closure__ and {"RID", "SLOT"} <= f.__globals__.keys(), "changed helper")
    check = FunctionType(f.__code__, {**f.__globals__, "RID": RID, "SLOT": SLOT}, f.__name__)
    return check(raw, final=final, qr7=qr7, now=now, external=external, diagnostic=diagnostic)
