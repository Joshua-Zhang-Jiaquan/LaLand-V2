"""The experiment has two named training releases. All earlier roles are read-only."""

from itertools import combinations
import json
from pathlib import Path
from types import SimpleNamespace

from confirmation_training.binding import bind
from prefix_counts import stream
from prefix_counts.counter import need
from signature_gate import packets as previous

HERE = Path(__file__).resolve().parent
DESIGN = "cfa84522cdcbe6af50c52ca3d8e8c72ff735299fecf09f80a0c5a70393ecbf7c"
ROLES = {
    "first": (
        "part-07681",
        "a8929074926bb59201a87b18c238fb43c882bd31868159f889772112fe00b988",
        64234,
        26001,
    ),
    "second": (
        "part-08193",
        "d71db50193293f4deec5b9a62ab023bc5f8abefc16dc0d2fc4ccc6a36a590e6c",
        64286,
        26003,
    ),
}


def approved():
    previous.approved_inventory()
    spec = previous.public(HERE / "DESIGN.md", DESIGN).decode()
    rows = json.loads(
        previous.public(previous.ROOT / "results/hl-block200/inventory.json", previous.INVENTORY)
    )["verified"]
    need(tuple(ROLES) == ("first", "second"), "missing release")
    for role, (name, pin, labels, seed) in ROLES.items():
        target = dict(start=int(name[-5:]), release=pin, positions=67108864, labels=labels)
        need(
            [x for x in rows if x["start"] == target["start"]] == [target]
            and all(t in spec for t in (name, pin, f"{labels:,}", f"{seed}, {seed+1}"))
            and (name, pin) not in previous.ROLES.values()
            and role not in previous.ROLES,
            "unexpected training packet",
        )


def packet(role):
    need(role in ROLES, "unapproved training role")
    name, pin, _, _ = ROLES[role]
    return name, role, pin


# The original parser enforces no development split, tokenizer, task counts and hashes.
load = bind(previous.load, packet=packet)
inventory_rows = bind(previous.inventory_rows, load=load)


def disjoint(groups):
    need(tuple(groups) == (*previous.ROLES, *ROLES), "incomplete inventory")
    fields = previous.FIELDS
    counts = {k: {f: len(x[f]) for f in fields} for k, x in groups.items()}
    need(all(c["row"] == 4096 and all(c.values()) for c in counts.values()), "empty identity set")
    shared = {}
    for a, b in combinations(groups, 2):
        common = {f: len(groups[a][f] & groups[b][f]) for f in fields}
        need(not any(common.values()), "training inputs overlap")
        shared[a + "_vs_" + b] = common
    return dict(distinct=counts, shared=shared)


def inventory(root, fit):
    approved()
    groups = {k: previous.inventory_rows(root, k, fit) for k in previous.ROLES}
    groups.update({k: inventory_rows(root, k, fit) for k in ROLES})
    return disjoint(groups)


def stream_for(role):
    """Adapt only the data provider. Both read-only generators expect their OUT interface."""
    item = packet(role)

    def source(root, key, fit):
        need(key == "out", "ambiguous packet")
        return load(root, role, fit)

    def queries(root, key, fit):
        need(key == "out", "ambiguous linked role")
        return fit.prior.packets(root, item)

    provider = SimpleNamespace(load=source, linked=queries)
    return SimpleNamespace(
        ordinary=bind(stream.ordinary, packets=provider),
        linked=bind(stream.linked, packets=provider),
    )
