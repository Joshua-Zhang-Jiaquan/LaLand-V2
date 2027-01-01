"""Read-only checks of the additional slot and previous settled charge(s)."""
from types import CodeType, FunctionType

from generated_device import allocation as numerical
from generated_device import release
from .entry import RID, TIMED, raw, require

FINAL = numerical.FINAL
SLOT = RID + "/001"
SPEED = TIMED + "/001"
ENTRY = "experiments/icml2027/stable_device/entry.py"
CHECK = release.CHECK


def materialize(repo, root, commit, tree, *, expected):
    info = release.materialize(repo, root, commit, tree, expected=expected)
    p = root / commit / ENTRY
    require(p.resolve(strict=True) == p and p.is_file(), "missing strict launcher")
    return dict(info, entry=raw(p))


def _paid(states, key, job, *, first):
    name = key.split("/")[0]
    seen = [s for s in states if type(s) is str and s.startswith(name + "/")]
    require(seen == [key] and numerical._name(job), "missing prior or repeated attempt")
    r = states[key]
    require(type(r) is dict and r.get("id") == job and r.get("status") == "job_succeeded"
            and type(r.get("hours")) in (float, int) and 0 < r["hours"] <= 4
            and (not first or abs(r["hours"] - 397 * 8 / 3600) <= 5e-6),
            "unexpected prior invoice")


def scope(raw, *, prior, final, qr7, now, external, diagnostic=None, recheck=None):
    require(type(raw) is dict and type(raw.get("states")) is dict, "missing inventory")
    states = raw["states"]
    _paid(states, numerical.SLOT, prior, first=True)
    require(not any(type(k) is str and k.startswith("sustained-d2-131k-s42/") for k in states),
            "timing attempt on failed release")
    if recheck is None:
        require(not any(type(k) is str and k.startswith(TIMED + "/") for k in states),
                "premature timing")
    else:
        _paid(states, SLOT, recheck, first=False)
    f = numerical.scope
    names = set(f.__code__.co_names)
    for block in f.__code__.co_consts:
        if type(block) is CodeType:
            names.update(block.co_names)
    require(not f.__closure__ and {"RID", "SLOT"} <= names & f.__globals__.keys(),
            "changed allocation helper")
    rid, slot = (RID, SLOT) if recheck is None else (TIMED, SPEED)
    check = FunctionType(f.__code__, {**f.__globals__, "RID": rid, "SLOT": slot}, f.__name__)
    return check(raw, final=final, qr7=qr7, now=now, external=external, diagnostic=diagnostic)
