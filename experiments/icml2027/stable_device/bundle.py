"""Authenticate the failure, the new check and, conditionally, the separate speed trial."""
from generated_device import bundle as original
from sustained_protocol import bundle as timed

from . import checks, entry
from .entry import RID, TIMED, bind, canonical, require


def basis(folder, review, meta, *, rate=False):
    """Confirm the prerequisite, release and four-reader identities before work."""
    entry.check_review(review, rate)
    prior = review["prior"]
    previous = replay if rate else original.replay
    summary, receipt = previous(folder, prior["ticket"], prior["receipt"])
    before, ticket = original._blob(folder / "manifest.json")
    earlier, review_pin = original._blob(folder / "review.json")
    report, report_pin = original._blob(folder / "report.json")
    require(ticket == prior["ticket"] and receipt == prior["receipt"]
            and review_pin == before["review"] and report_pin == prior["report"]
            and earlier["closed"] == review["closed"] and meta["release"] == review["release"]
            and entry.pin(meta["commit"]) and summary["passed"] is rate,
            "missing prerequisite or mixed readers")
    if rate:
        require(before["commit"] == meta["commit"] and before["release"] == meta["release"],
                "different strict source")
    else:
        require((before["commit"], before["release"]) == entry.PREVIOUS
                and before["commit"] != meta["commit"] and before["release"] != meta["release"],
                "expected the original failed release")
    return report


def replay(folder, ticket, expected=None):
    """Rederive the aggregate, including the separate inventory and probe audits."""
    check = bind(original.replay, RID=RID, spec=entry.spec, check_review=entry.check_review,
                 validate=checks.validate)
    summary, receipt = check(folder, ticket, expected)
    meta, manifest = original._blob(folder / "manifest.json")
    review, pin = original._blob(folder / "review.json")
    require(manifest == ticket and pin == meta["review"], "manifest or review changed")
    prior = folder.parents[3] / entry.base.RID / "ledger" / entry.base.RID / "001"
    basis(prior, review, meta)
    return summary, receipt


def replay_timing(folder, arithmetic, ticket, expected=None):
    check = bind(timed.replay, RID=TIMED, spec=lambda: entry.spec(True),
                 check_review=lambda x: entry.check_review(x, True),
                 validate=checks.validate_timing,
                 basis=lambda f, r, m: basis(f, r, m, rate=True))
    return check(folder, arithmetic, ticket, expected)
