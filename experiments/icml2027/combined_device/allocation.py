"""Seven completed diagnostics followed by at most one new numerical and timing pair."""
from generated_device import allocation as original, release
from stable_device import allocation as strict
from reuse_device import allocation as earlier
from .entry import RID, TIMED, bind, require

FINAL = original.FINAL
SLOT, SPEED = RID + "/001", TIMED + "/001"
ENTRY = "experiments/icml2027/combined_device/entry.py"
CHECK = release.CHECK
materialize = bind(earlier.materialize, ENTRY=ENTRY)


def scope(raw, *, prior, recheck, timing, ticks, component, integrated, throughput, reuse,
          final, qr7, now, external, numerical=None, numerical_ms=None, diagnostic=None):
    require(type(raw) is dict and type(raw.get("states")) is dict, "missing inventory")
    states = raw["states"]
    strict._paid(states, earlier.SLOT, reuse, first=False)
    require(abs(states[earlier.SLOT]["hours"] - 140*8/3600) <= 5e-6, "changed study invoice")
    if numerical is None:
        require(numerical_ms is None and not any(type(k) is str and k.startswith(TIMED + "/")
                                                 for k in states), "premature timing")
        rid, slot = RID, SLOT
    else:
        strict._paid(states, SLOT, numerical, first=False)
        require(type(numerical_ms) is int and 0 < numerical_ms <= 30*60000
                and abs(states[SLOT]["hours"] - numerical_ms*8/3600000) <= 5e-6,
                "changed arithmetic invoice")
        rid, slot = TIMED, SPEED
    return bind(earlier.scope, RID=rid, SLOT=slot)(
        raw, prior=prior, recheck=recheck, timing=timing, ticks=ticks, component=component,
        integrated=integrated, throughput=throughput, final=final, qr7=qr7, now=now,
        external=external, diagnostic=diagnostic)
