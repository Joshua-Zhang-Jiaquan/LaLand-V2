"""Check the gate, logical work and every inherited aggregate."""

from hashlib import sha256
from math import log

from interrupted.verify import validate as verify_prior
from short_report_262 import count, keys, number, require
from vote_state import wire

from . import header, report


def cost(e, s):
    keys(e, ("choices", "prefix_error", "step_error", "envelope_error", "maximum_excess",
             "distinct_mask_probes", "maximum_selected_bytes", "total_selected_bytes",
             "earlier_lookups"))
    choices = e["choices"]
    keys(choices, ("prompt", "flat", "exchange", "removed"))
    for row in choices.values():
        keys(row, ("first", "abstained", "filler"))
        require(sum(count(x, 240) for x in row.values()) == 240, "bad address count")
    require(choices["removed"]["first"] == 0, "selected empty page")
    active = 240-choices["prompt"]["abstained"]
    require(count(e["earlier_lookups"], 61440) == 256*active, "wrong lookup total")
    require(count(e["distinct_mask_probes"], 3840*240) >= 240, "wrong prompt cost")
    peak = count(e["maximum_selected_bytes"], 638856)
    total = count(e["total_selected_bytes"], peak*active)
    require((not active and peak == total == 0) or
            (active and peak >= 49200 and total >= peak + 49200*(active-1)
             and peak % 12 == total % 12 == 0), "wrong selected-page storage")
    for k in ("prefix_error", "step_error", "envelope_error"):
        require(number(e[k], 0.) <= 2.e-9, "likelihood check")
    extra = number(e["maximum_excess"], 0.)
    require(extra <= log(2.)+2.e-9, "excess above bound")
    for k in ("recent", "selected"):
        require(-256*s["effects"][k]["mean"] <= extra+2.e-9, "inconsistent excess")


def validate(result, original):
    keys(result, ("source", "comparison", "evidence"))
    verify_prior(original)
    require(original["comparison"]["decisions"]["advance"] is True,
            "ineligible parent")
    stamp = sha256(wire(original)).hexdigest()
    require(wire(result["source"]) == wire(header(stamp)), "changed descriptor")
    s, previous = report.validate(result["comparison"]), original["comparison"]
    cost(result["evidence"], s)
    for a, b in zip((s, *s["splits"]), (previous, *previous["splits"]), strict=True):
        require(a["flagged"] == b["flagged"], "different sensitivity population")
        for name in ("recent", "posterior", "alone", "global", "native"):
            require(wire(a["levels"][name]) == wire(b["levels"][name]), "changed control")
    return result
