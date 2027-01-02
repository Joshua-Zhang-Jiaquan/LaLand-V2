"""Project authenticated reports in memory. No raw record or teacher hash is exported."""
from clock_device import entry
from combined_effect import project as paired
from graph_effect import HISTORY
from graph_effect.project import _equal, _hash, _keys
from stable_device.entry import bind, pin, require

from . import BASE, effect, reference

VERSION = "d2-clock-agreement-v1"
_ROLES = {"graph": "combined", "combined": "clock",
          "graph_timing": "combined_timing", "combined_timing": "clock_timing"}


def _pins(pins, keys):
    _keys(pins, keys)
    require(all(map(pin, pins.values())) and len(set(pins.values())) == len(pins)
            and pins["graph"] == entry.PRIOR_STRICT
            and ("graph_timing" not in keys or pins["graph_timing"] == entry.PRIOR_TIMING),
            "invalid worker report pins")


def _compare(fn):
    # Keep the existing six-update and 120-update verifier bytecode and guards.
    # Bind only the historical pins, output labels, and version in private copies.
    return bind(fn, VERSION=VERSION, _pins=_pins, _effect=bind(paired._effect, effect=effect))


def _roles(values, timed, *, public):
    keys = tuple(_ROLES)[:4 if timed else 2]
    _keys(values, keys if public else [_ROLES[k] for k in keys])
    return ({_ROLES[k]: values[k] for k in keys} if public
            else {k: values[_ROLES[k]] for k in keys})


def _baseline(prior, timed):
    hashes = dict(combined=_hash(prior["arithmetic"]["summary"]))
    if timed:
        raw = prior["timing"]["summary"]
        hashes["combined_timing"] = _hash({k: v for k, v in raw.items() if k != "launcher_seconds"})
    return hashes


def project(combined, clock, *, pins, combined_timing=None, clock_timing=None):
    """Require independent raw SHA-256 pins, with both timing reports or neither."""
    timed = combined_timing is not None
    require(timed == (clock_timing is not None), "incomplete timing pair")
    prior = reference(timed)
    proof = _compare(paired.project)(
        combined, clock, pins=_roles(pins, timed, public=False),
        graph_timing=combined_timing, combined_timing=clock_timing,
    )
    for key in ("reports", "summaries"):
        proof[key] = _roles(proof[key], timed, public=True)
    require(_baseline(prior, timed).items() <= proof["summaries"].items(),
            "combined summaries disagree with the public reference")
    # The rank input commitment covers ids, mask, time, weights, linked flag
    # and teacher targets. The frozen teacher fingerprint is separately bound.
    proof.update(design=entry.DESIGN, baseline=dict(BASE),
                 teacher=_equal(combined["initial"]["teacher"], clock["initial"]["teacher"]),
                 inputs={k: _equal(clock["updates"][k]["identity"]["inputs"],
                                   combined["updates"][v]["identity"]["inputs"])
                         for k, v in HISTORY.items()})
    return proof


def matched(proof, clock):
    """Read eligibility from an already verified arithmetic proof."""
    return (paired.matched(proof, clock) and proof["teacher"] is True
            and all(x is True for x in proof["inputs"].values()))


def verify(proof, combined, clock, combined_timing=None, clock_timing=None):
    """Validate summaries and agreement claims. Only raw replay can reproduce tensor checks."""
    timed = combined_timing is not None
    require(timed == (clock_timing is not None), "incomplete timing summaries")
    prior = reference(timed)
    require(_equal(combined, prior["arithmetic"]["summary"])
            and (not timed or _equal(combined_timing, prior["timing"]["summary"])),
            "different combined public summaries")
    return _verify(proof, combined, clock, combined_timing, clock_timing)


def _verify(proof, combined, clock, combined_timing, clock_timing):
    """The renderer already loaded this exact pair with reference()."""
    timed = combined_timing is not None
    _keys(proof, ("version", "reports", "summaries", *paired.FLAGS, "updates", "timing",
                  "effect", "design", "baseline", "teacher", "inputs"))
    _keys(proof["inputs"], HISTORY)
    _keys(proof["updates"], HISTORY)
    require(proof["design"] == entry.DESIGN and proof["baseline"] == BASE
            and type(proof["teacher"]) is bool and (not proof["starts"] or proof["teacher"])
            and all(type(v) is bool and (v or not proof["updates"][k])
                    for k, v in proof["inputs"].items()),
            "inconsistent design, inputs or teacher")
    for name in clock["comparisons"]:
        left, right = name.split("_vs_")
        require(proof["inputs"][left] == proof["inputs"][right], "contradictory paired inputs")
    core = {k: v for k, v in proof.items() if k not in ("design", "baseline", "teacher", "inputs")}
    for key in ("reports", "summaries"):
        core[key] = _roles(core[key], timed, public=False)
    return _compare(paired.verify)(core, combined, clock, combined_timing, clock_timing)
