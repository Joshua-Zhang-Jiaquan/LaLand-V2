"""Check nine prior diagnostic slots, then one clock numerical and optional timing slot."""
from combined_device import allocation as combined_slots
from generated_device import allocation as original, release

from . import entry
from .entry import RID, TIMED, bind, require

FINAL = original.FINAL
SLOT, SPEED = RID + "/001", TIMED + "/001"
ENTRY = "experiments/icml2027/clock_device/entry.py"
CHECK = release.CHECK
materialize = bind(combined_slots.materialize, ENTRY=ENTRY)


def _paid(states, slot, job, milliseconds):
    attempts = [k for k in states if type(k) is str and k.startswith(slot.split("/")[0] + "/")]
    require(attempts == [slot] and original._name(job), "missing or repeated combined attempt")
    row = states[slot]
    require(type(row) is dict and row.get("id") == job and row.get("status") == "job_succeeded"
            and type(row.get("hours")) in (int, float) and row["hours"] > 0
            and abs(row["hours"] - milliseconds * 8 / 3600000) <= 5e-6,
            "changed combined charge or identity")


def scope(raw, *, prior, recheck, timing, ticks, component, integrated, throughput, reuse,
          combined, combined_rate, final, qr7, now, external,
          numerical=None, numerical_ms=None, diagnostic=None):
    """Keep the full combined API. The two new terminal arguments are scheduler identities."""
    entry.configured()
    require(type(raw) is dict and type(raw.get("states")) is dict, "missing inventory")
    _paid(raw["states"], combined_slots.SLOT, combined, entry.COMBINED_MS)
    _paid(raw["states"], combined_slots.SPEED, combined_rate, entry.COMBINED_RATE_MS)
    check = bind(combined_slots.scope, RID=RID, SLOT=SLOT, TIMED=TIMED, SPEED=SPEED)
    return check(raw, prior=prior, recheck=recheck, timing=timing, ticks=ticks,
                 component=component, integrated=integrated, throughput=throughput, reuse=reuse,
                 final=final, qr7=qr7, now=now, external=external,
                 numerical=numerical, numerical_ms=numerical_ms, diagnostic=diagnostic)
