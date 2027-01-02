"""Public projection, constants and original source commitments."""

from hashlib import sha256
from pathlib import Path

from ordinary_backoff import HERE as PRIOR, LEVELS, check, read, wire
from ordinary_backoff.table import validate

HERE = Path(__file__).resolve().parent
DESIGN = "2af4b9c6ab4c98aec34d6da5be64978d5936863d76c16ef4d078a40e6b980c3c"
PARENT = "e9157f750b73beb7f5d9ef2ec55fd094433dba87ebd23ea12918431d61057db3"
VIEWS = ("local","intact","exchange")
CACHED = ("calibrated4","calibrated16","calibrated_exchange")
FIXED = ("constant4","constant16","constant_exchange")
ORDER = (*LEVELS, *CACHED, *FIXED, "redistributed16")
AUDITS = ("max_error","exact_excess","short_excess","pair_excess","native_excess")
DIAG = ("inherited","distribution_changes","loss_changes")
WORK = ("exact","returned","kept","four_covered","short","covered","atoms",
        *(f"{name}_{j}" for j in (1,2,3) for name in ("active","returned","covered")))
GAINS = ("native_supported","native_unsupported","adaptive_supported","adaptive_unsupported")

CONTRASTS = {
    "calibration": ("intact", "calibrated16"),
    "history": ("calibrated4", "calibrated16"),
    "opening": ("calibrated_exchange", "calibrated16"),
    "address": ("redistributed16", "intact"),
}
STATE = dict(calibrated_fp64=8, calibrated_addresses=0, original_fp64_max=10,
             original_addresses_max=4, active_log_weights_updated=4)


def parent():
    check(sha256((HERE/"DESIGN.md").read_bytes()).hexdigest()==DESIGN, "changed design")
    return validate(read(PRIOR/"result.json",PARENT))


def header(old):
    files = "__init__ schema reference measure stats run".split()
    stamp = {f:sha256((HERE/(f+".py")).read_bytes()).hexdigest() for f in files}
    fields = ("step","arm","seed","terms","checkpoint","split","positions","selection",
              "documents","targets","pairs","draws","units")
    return dict(version="address-free-interpolation-v1", design=DESIGN, parent=PARENT,
                implementation=sha256(wire(stamp)).hexdigest(), state=STATE,
                **{k:old[k] for k in fields})


def decision(contrasts):
    def sign(k):
        item = contrasts[k]
        low,high = item["band95"]
        if not item["scale"]:
            return "unresolved"
        return "gain" if low>0 else "loss" if high<0 else "unresolved"
    return dict(calibration=sign("calibration"), address=sign("address"),
                extra_history=sign("history")==sign("opening")=="gain")


def cost(view, counts):
    n = 61440
    width = 4096 if view=="local" else 16384
    return dict(four_queries=n, short_queries=3*(n-counts["exact"]),
                votes=counts["returned"]+sum(counts[f"returned_{k}"] for k in (1,2,3)),
                active_gates=counts["exact"]+counts["short"],
                supported=counts["four_covered"]+counts["covered"],
                four_entries=240*(width-4), short_entries=240*(3*width-6))
