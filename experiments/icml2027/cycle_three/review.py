"""Require successful prior screens, a fresh development commitment and an immutable release."""

from confirmation_training.binding import bind
from cycle_two import review as prior_review, campaign as previous
from data import read
from evaluation.long_context import digest, is_hash
from . import layout
from .campaign import VERSION, Recipe, ROSTER, identity, design, endpoint, require
from .train import preflight


def prepare(private, pilot, commit, arms, steps, minutes, extensions=()):
    prior = {}
    for arm in previous.ROSTER:
        rid = previous.design(arm)["id"]
        work = private / "ledger" / rid / "002"
        receipt = read(work / "closed.json")
        pin = read(work / "manifest.json")["iterative_review"]
        require(
            is_hash(pin)
            and receipt["status"] == "job_succeeded"
            and receipt["job_id"] == read(work / "receipt.json")["job_id"],
            "unverified prior allocation",
        )
        ticket = read(private / "locks" / previous.VERSION / (pin + ".json"))
        result = read(private / "results" / rid / "dev-512.json")
        require(
            digest(ticket) == pin
            and ticket["panel"] == previous.layout.PANEL
            and ticket["recipes"][rid] == digest(previous.design(arm))
            and previous.layout.cases(result) == ticket["cases"],
            "unverified prior layout",
        )
        previous.layout.summary(result)
        prior[arm] = digest(result)
    require(steps == 2048 or not extensions, "unexpected extension roster")
    create = bind(
        prior_review.prepare,
        VERSION=VERSION,
        ROSTER=ROSTER,
        identity=identity,
        layout=layout,
        design=design,
        Recipe=Recipe,
        endpoint=endpoint,
        preflight=preflight,
    )
    batch = create(private, pilot, commit, arms, steps, minutes, extensions)
    ticket = batch["ticket"]
    ticket.update(prior_panel=previous.layout.PANEL, previous_screens=prior)
    require(ticket["panel"] not in (ticket["prior_panel"], layout.dev.PANEL), "reused panel")
    return dict(batch, review=digest(ticket))
