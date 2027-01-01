"""Verify the six prior charges, outstanding commitments and the new diagnosis scope."""
from generated_device import allocation as original, release
from graph_device import allocation as graph
from .entry import RID, bind, raw as digest, require

FINAL = original.FINAL
SLOT = RID + "/001"
ENTRY = "experiments/icml2027/reuse_device/entry.py"
CHECK = release.CHECK
materialize = bind(graph.materialize, ENTRY=ENTRY)


def scope(raw, *, prior, recheck, timing, ticks, component, integrated, throughput,
          final, qr7, now, external, diagnostic=None):
    require(type(raw) is dict and type(raw.get("states")) is dict, "missing inventory")
    states = raw["states"]
    items = [k for k in states if type(k) is str and k.startswith(graph.TIMED + "/")]
    require(items == [graph.SPEED] and original._name(throughput),
            "missing or repeated integrated clock")
    row = states[graph.SPEED]
    require(type(row) is dict and row.get("status") == "job_succeeded"
            and row.get("id") == throughput and type(row.get("hours")) in (float, int)
            and abs(row["hours"] - 1908*8/3600) <= 5e-6, "clock invoice disagreement")
    check = bind(graph.scope, TIMED=RID, SPEED=SLOT)
    return check(raw, prior=prior, recheck=recheck, timing=timing, ticks=ticks,
                 component=component, graph=integrated, graph_ms=458000,
                 final=final, qr7=qr7, now=now, external=external, diagnostic=diagnostic)
