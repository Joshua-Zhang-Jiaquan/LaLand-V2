"""Authenticate the component trial and new arithmetic before the separate rate trial."""
from generated_device import bundle as original
from stable_device import checks
from sustained_protocol import bundle as timed
from unit_device import bundle as units

from . import entry
from .entry import RID, TIMED, bind, canonical, require


def previous(folder, name):
    return folder.parents[3] / name / "ledger" / name / "001"


def ready(summary, result, reference):
    require(summary["passed"] is True and summary["exact"] is True
            and len(summary["comparisons"]) == 5
            and all(v["passed"] is True and v["exact"] is True
                    for v in summary["comparisons"].values()), "inexact replay or restart")
    for k in ("initial", "steps", "settings", "torch"):
        require(canonical(result[k]) == canonical(reference[k]), "changed strict " + k)
    for key, old in (("n1", "c1"), ("n2", "c2"), ("nr", "cr"),
                     ("c1", "c1"), ("c2", "c2"), ("cr", "cr")):
        require(canonical(result["updates"][key]) == canonical(reference["updates"][old]),
                "changed strict update " + key)


def basis(folder, review, meta, *, rate=False):
    entry.check_review(review, rate)
    prior = review["prior"]
    before, ticket = original._blob(folder / "manifest.json")
    earlier, review_pin = original._blob(folder / "review.json")
    report, report_pin = original._blob(folder / "report.json")
    require(ticket == prior["ticket"] and review_pin == before["review"]
            and report_pin == prior["report"] and meta["release"] == review["release"]
            and earlier["closed"] == review["closed"] and entry.pin(meta["commit"]),
            "different prerequisite, release or readers")
    if not rate:
        where = previous(folder, entry.strict.TIMED)
        summary, receipt = units.replay(folder, where, ticket, prior["receipt"])
        require(receipt == prior["receipt"] and summary["decoder"]["green"] is True,
                "decoder component did not pass")
        require((before["commit"], before["release"]) == entry.PREVIOUS
                and meta["commit"] != before["commit"] and meta["release"] != before["release"],
                "wrong component release")
    else:
        require(before["commit"] == meta["commit"] and before["release"] == meta["release"],
                "arithmetic and timing releases differ")
        summary, receipt = replay(folder, ticket, prior["receipt"])
        require(receipt == prior["receipt"], "changed replay witness")
        reference, h = original._blob(previous(folder, entry.strict.RID) / "report.json")
        require(h == entry.PRIOR_STRICT, "changed reference")
        ready(summary, report, reference)
    return report


def replay(folder, ticket, expected=None):
    """Rederive the aggregate, including the separate inventory and probe audits."""
    check = bind(original.replay, RID=RID, spec=entry.spec, check_review=entry.check_review,
                 validate=checks.validate)
    summary, receipt = check(folder, ticket, expected)
    meta, manifest = original._blob(folder / "manifest.json")
    review, pin = original._blob(folder / "review.json")
    require(manifest == ticket and pin == meta["review"], "manifest or review changed")
    prior = previous(folder, entry.units.RID)
    basis(prior, review, meta)
    return summary, receipt


def replay_timing(folder, arithmetic, ticket, expected=None):
    check = bind(timed.replay, RID=TIMED, spec=lambda: entry.spec(True),
                 check_review=lambda x: entry.check_review(x, True),
                 validate=checks.validate_timing,
                 basis=lambda f, r, m: basis(f, r, m, rate=True))
    return check(folder, arithmetic, ticket, expected)
