"""Read-only ledger validation for one graph comparison or the later rate trial."""
from generated_device import allocation as original, release
from stable_device import allocation as strict
from unit_device import allocation as units
from .entry import RID, TIMED, bind, raw as digest, require

FINAL = original.FINAL
SLOT, SPEED = RID + "/001", TIMED + "/001"
ENTRY = "experiments/icml2027/graph_device/entry.py"
CHECK = release.CHECK


def materialize(repo, root, commit, tree, *, expected):
    info = release.materialize(repo, root, commit, tree, expected=expected)
    p = root / commit / ENTRY
    require(p.resolve(strict=True) == p and p.is_file(), "missing decoder replay launcher")
    return dict(info, entry=digest(p))


def scope(raw, *, prior, recheck, timing, ticks, component, final, qr7, now, external,
          graph=None, graph_ms=None, diagnostic=None):
    require(type(raw) is dict and type(raw.get("states")) is dict and ticks == 3290000,
            "missing inventory or wrong timing invoice")
    states = raw["states"]
    strict._paid(states, units.SLOT, component, first=False)
    require(abs(states[units.SLOT]["hours"] - 72*8/3600) <= 5e-6, "changed unit charge")
    if graph is None:
        require(graph_ms is None and not any(type(k) is str and k.startswith(TIMED+"/")
                                           for k in states), "premature timing")
        rid, slot = RID, SLOT
    else:
        strict._paid(states, SLOT, graph, first=False)
        require(type(graph_ms) is int and 0 < graph_ms <= 30*60000
                and abs(states[SLOT]["hours"] - graph_ms*8/3600000) <= 5e-6,
                "changed replay invoice")
        rid, slot = TIMED, SPEED
    check = bind(units.scope, RID=rid, SLOT=slot)
    return check(raw, prior=prior, recheck=recheck, timing=timing, ticks=ticks,
                 final=final, qr7=qr7, now=now, external=external, diagnostic=diagnostic)
