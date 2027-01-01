"""Pure inventory checks for a single throughput reading after the D2 rehearsal."""

from types import CodeType, FunctionType

from generated_device import allocation as numerical
from generated_device import release
from .entry import RID, raw, require

FINAL = numerical.FINAL
SLOT = RID + "/001"
ENTRY = "experiments/icml2027/sustained_protocol/entry.py"
CHECK = release.CHECK


def materialize(repo, root, commit, tree, *, expected):
    """Rebuild the very same Git inventory, reporting the measurement entry digest."""
    info = release.materialize(repo, root, commit, tree, expected=expected)
    member = root / commit / ENTRY
    require(member.resolve(strict=True) == member and member.is_file(),
            "missing measurement entry")
    return dict(info, entry=raw(member))


def scope(raw, *, prior, final, qr7, now, external, diagnostic=None):
    """Require the numerical invoice and include the generated worker in the same pool.

    The caller verifies all scheduler identities, billing approvals, invoice
    digests, source manifests and numerical evidence. This does not dispatch.
    """
    require(type(raw) is dict and type(raw.get("states")) is dict, "missing inventory")
    seen = [k for k in raw["states"] if type(k) is str and k.startswith(numerical.RID + "/")]
    require(seen == [numerical.SLOT], "missing or repeated numerical rehearsal")
    row = raw["states"][numerical.SLOT]
    require(
        type(row) is dict and numerical._name(prior)
        and row.get("id") == prior and row.get("status") == "job_succeeded"
        and type(row.get("hours")) in (float, int) and 0 < row["hours"] <= 4,
        "incomplete, replaced or over-budget numerical attempt",
    )
    # Preserve the eight-card, source, final-reader, QR7 and external checks.
    f = numerical.scope
    names = set(f.__code__.co_names)
    for block in f.__code__.co_consts:
        if type(block) is CodeType:
            names.update(block.co_names)
    require(not f.__closure__ and {"RID", "SLOT"} <= names & f.__globals__.keys(),
            "allocation schema changed")
    check = FunctionType(f.__code__, {**f.__globals__, "RID": RID, "SLOT": SLOT}, f.__name__)
    return check(raw, final=final, qr7=qr7, now=now, external=external, diagnostic=diagnostic)
