"""Public evidence for clock reuse, conditional on a verified combined D2 pair."""
from pathlib import Path

from clock_device import entry
import combined_effect
from combined_effect import project as history, validate
from graph_effect import envelope, read
from stable_device.entry import pin, require

ROOT = Path(__file__).resolve().parents[1] / "combined_device"
# Public canonical files, distinct from raw worker reports or job receipts.
BASE = {
    "arithmetic": "6476582d61396caa18315ca7e546180c461ef56aa28f38b0f568291983e78d65",
    "timing": "50faf577fa8794fdd356043fb1d019365e8aad14c5ec7df037b3ad975513d487",
    "matches": "877905656217530d4a62dac1abc0179a05744634e34768e08ba542eff94d7749"
}


def reference(timed):
    """Require the complete prior timing result even for a clock arithmetic report."""
    entry.configured()
    require(type(timed) is bool and type(BASE) is dict
            and BASE.keys() == {"arithmetic", "timing", "matches"}
            and all(map(pin, BASE.values())) and len(set(BASE.values())) == 3,
            "missing combined public evidence pins")
    prior = {k: envelope(ROOT / (k + ".json"), BASE[k]) for k in ("arithmetic", "timing")}
    proof = read(ROOT / "matches.json", BASE["matches"])
    graph = combined_effect.reference(True)
    receipts = {v["receipt"] for t in (graph, prior) for v in t.values()}
    require(len(receipts) == 4 and prior["timing"]["receipt"] == entry.UNIT["receipt"],
            "wrong or reused combined receipt")
    a, t = (prior[k]["summary"] for k in ("arithmetic", "timing"))
    verified = history.verify(proof, graph["arithmetic"]["summary"], a,
                              graph["timing"]["summary"], t)
    require(verified is not None and proof["reports"]["combined"] == entry.PRIOR_STRICT
            and proof["reports"]["combined_timing"] == entry.PRIOR_TIMING,
            "unmatched combined history")
    require(a["max_worker_seconds"] * 1000 <= entry.COMBINED_MS + 1e-6
            and max(t["launcher_seconds"], t["max_worker_seconds"]) * 1000
            <= entry.COMBINED_RATE_MS + 1e-6, "prior measurement exceeds its invoice")
    return prior if timed else {"arithmetic": prior["arithmetic"]}


def effect(combined, clock):
    """Signed differences between matched windows, excluding all billing overhead."""
    result = combined_effect.effect(combined, clock)
    for row in result["positions_per_second"].values():
        row["clock"] = row.pop("combined")
        row["combined"] = row.pop("graph")
        row["saved_h100_seconds_per_update"] = 8 * row["saved_seconds_per_update"]
    return result
