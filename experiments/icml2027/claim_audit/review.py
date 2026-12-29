"""Offline reader. No filesystem discovery, accelerator, inference or permission grant."""

import copy
import json

from data import check
from confirmation import contract as co
from confirmation.review import review as paired_review, evidence_id
from evaluation import decision
from evaluation.long_context import digest
from . import cost, distance, protocol


def _decode(raw):
    def unique(pairs):
        check(len(dict(pairs)) == len(pairs), "duplicate field")
        return dict(pairs)

    def reject(value):
        raise ValueError("unsupported number")

    check(type(raw) is bytes, "UTF-8 JSON bytes required")
    return json.loads(raw.decode("utf8"), object_pairs_hook=unique, parse_constant=reject)


def _read(reader, section):
    with reader(section) as raw:
        value = _decode(raw)
    return value


def _review(intent, reader, pins):
    protocol.preflight(intent, **pins)
    lock, receipt = pins["lock"], pins["receipt"]
    packet = _read(reader, "packet")
    protocol.keys(
        packet, ("comparisons", "histories", "timings", "inventory", "nominees", "previous")
    )
    protocol.keys(packet["comparisons"], decision.BASES)
    check(
        evidence_id(pins["expected"], packet["comparisons"], packet["histories"], packet["timings"])
        == receipt["evidence"],
        "changed paired packet",
    )
    manifest = co.verify_panels(packet["comparisons"], lock, inventory=packet["inventory"])
    far = distance.index(packet, manifest)
    cells = cost.index(intent, lock, packet)
    cost.check_clock(cells, receipt)
    verified = paired_review(
        **packet,
        lock=lock,
        registered=pins["registered"],
        expected=pins["expected"],
        expected_evidence=receipt["evidence"],
    )

    blind = _read(reader, "predictions")
    protocol.keys(blind, ("serving", "far"))
    check(digest(blind) == receipt["outputs_sha256"], "changed blinded predictions")
    cost.check_outputs(cells, blind["serving"])
    distance.check_outputs(far, blind["far"])
    targets = _read(reader, "targets")
    protocol.keys(targets, ("serving", "far"))
    check(digest(targets) == pins["seal"]["targets_sha256"], "changed targets")
    costs = cost.grade(cells, blind["serving"], targets["serving"])
    bits = distance.grade(far, blind["far"], targets["far"])
    observations = verified["observations"]
    result = dict(
        version=protocol.VERSION,
        stage=lock["stage"],
        fixture=intent["fixture"],
        review_required=True,
        pairs=len(lock["runs"]),
        interval=verified["interval"],
        matching={
            **{k: verified["comparisons"][k]["evidence"]["matched"] for k in decision.BASES},
            **{
                k: observations[k]
                for k in ("all_boundaries_passed", "within_cost_target", "matched_524k_exposure")
            },
        },
        serving_basis=lock["serving"]["basis"],
        serving=cost.aggregate(verified["serving"], costs),
        constructed_far=distance.aggregate(far, bits, packet, verified),
    )
    digest(result)  # Require finite JSON throughout, including derived ratios.
    return result


def review(intent, *, reader, **pins):
    """Authenticated metadata first. Only a trusted caller supplies the lazy reader."""
    try:
        return _review(copy.deepcopy(intent), reader, copy.deepcopy(pins))
    except Exception:
        # Custodial exceptions can contain paths, identifiers or tokens.
        pass
    raise ValueError("private claim audit rejected")
