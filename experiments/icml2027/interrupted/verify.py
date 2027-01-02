"""Verify the public projection without case-level data."""

from math import log

from short_report_262 import count, keys, near, number, require
from vote_state import DOMAINS, parent, wire

from . import header, report


def _checks(e, c):
    keys(e, ("active", "pages", "exact_postings", "short_postings", "atoms", "peak_atoms",
             "maximum_index_bytes", "total_index_bytes", "mean_aligned", "mean_recent",
             "strict_top", "gain_first64", "gain_remaining", "prefix_error", "step_error",
             "envelope_error", "excess_recent", "excess_alone"))
    n, m = 61440, 23
    probes = n*m
    require(count(e["pages"], probes) == probes, "wrong number of page probes")
    a = count(e["active"], probes)
    require(count(e["exact_postings"], 4*a) >= a, "missing exact matches")
    count(e["short_postings"], 12*(probes-a))
    peak = count(e["peak_atoms"], 12*(m+1))
    require(count(e["atoms"], peak*n) >= peak, "atom count")
    # Four distinct nonempty key tables per opening, each with at least one row.
    lo, hi = m*(49152+4*12), m*638856
    b = count(e["maximum_index_bytes"], hi)
    total = count(e["total_index_bytes"], b*240)
    require(lo <= b and total >= b + 239*lo and b % 12 == total % 12 == 0, "index bytes")
    count(e["strict_top"], n-240)
    aligned, recent = (number(e[k], 0.) for k in ("mean_aligned", "mean_recent"))
    require(aligned >= 1/(46*256) and recent >= 1/512 and aligned+recent <= 1.+1.e-12,
            "posterior mass")
    first, last = (number(e[k]) for k in ("gain_first64", "gain_remaining"))
    require(near((first+3*last)/4., c["effects"]["recent"]["mean"]), "positions disagree")
    for k in ("prefix_error", "step_error", "envelope_error"):
        require(number(e[k], 0.) <= 2.e-9, "probability check")
    for k, u in (("recent", 2.), ("alone", 46.)):
        peak = number(e["excess_"+k], 0.)
        require(peak <= log(u)+2.e-9 and -256*c["effects"][k]["mean"] <= peak+2.e-9,
                "cumulative regret")


def _overlap(o, c):
    names = ("own", "mate", "donor")
    duplicates = ("duplicate_mate_pairs", "duplicate_recipient_donor_pairs",
                  "duplicate_within_donor_pairs")
    keys(o, ("histories", "pairs", "duplicate_histories", "duplicate_openings", *duplicates,
             *(x+"_overlap_"+y for x in names for y in ("histories", "pairs"))))
    require(count(o["histories"], 240) == 240 and count(o["pairs"], 120) == 120
            and count(o["duplicate_histories"], 0) == 0, "bad sources")
    d = count(o["duplicate_openings"], 239)
    collisions = [count(o[k], 120) for k in duplicates]
    require((d or not any(collisions)) and collisions[0] <= d, "opening collisions")
    for name in names:
        p = count(o[name+"_overlap_pairs"], 120)
        require(count(o[name+"_overlap_histories"], 2*p) >= p, "overlap frequency")
    require(o["donor_overlap_pairs"] == c["flagged"], "sensitivity population")


def validate(result):
    keys(result, ("source", "comparison", "overlap", "evidence"))
    require(wire(result["source"]) == wire(header()), "wrong study")
    s = report.validate(result["comparison"])
    _checks(result["evidence"], s)
    _overlap(result["overlap"], s)
    old = parent("calibrated_cache")["levels"]
    for new, key in (("native", "native4"), ("recent", "calibrated4")):
        x, y = s["levels"][new], old[key]
        require(near(x["mean"], y["mean"])
                and all(near(x["by_domain"][d], y["by_domain"][d]) for d in DOMAINS),
                "moved ordinary controls")
    return result
