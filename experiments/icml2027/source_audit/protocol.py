"""Prospective commitments for exclusion metadata and deterministic panel assembly."""

import hashlib
import json
from pathlib import Path

from benchmark_adapters import render
from benchmarks import verify
from confirmation import contract as co, selection
from data import check
from evaluation import capacity, decision, long_context as memory
from evaluation.long_context import digest, is_hash

SOURCE_SHA256 = render.SOURCE_SHA256
VERSION = "source-boundary-v1"
FIT = ("pilot_training", "training", "teacher")
BENCHMARKS = tuple(f"benchmark_{s}" for s in verify.EXPECTED)
EXCLUSIONS = ("development", *BENCHMARKS, *FIT)
SECTIONS = ("pool", "language", "streams", "views")


def analysis_id():
    files = {p.name: p for p in Path(__file__).parent.glob("*.py")}
    for mod in (capacity, verify, render):
        files[mod.__name__] = Path(mod.__file__)
    return digest(
        dict(
            local={k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in files.items()},
            confirmation=co.analysis_id(),
            ledger=SOURCE_SHA256,
        )
    )


def keys(row, fields):
    check(type(row) is dict and row.keys() == set(fields), "unexpected metadata shape")


def positive(n):
    return type(n) is int and n > 0


def encode(rec):
    return (json.dumps(rec, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n").encode(
        "utf-8"
    )


def section(rows, *, attestation, complete):
    """Commit to canonical UTF-8 object lines. The external auditor signs their scope."""
    h = hashlib.sha256()
    n = 0
    for row in rows:
        h.update(encode(row))
        n += 1
    return dict(count=n, sha256=h.hexdigest(), attestation=attestation, complete=complete)


def _section(s, *, allow_empty=False):
    if s is None:
        return
    keys(s, ("count", "sha256", "attestation", "complete"))
    empty = (
        allow_empty
        and type(s["count"]) is int
        and s["count"] == 0
        and s["complete"] is True
        and s["attestation"] is not None
        and s["sha256"] == hashlib.sha256().hexdigest()
    )
    check(
        (positive(s["count"]) or empty)
        and is_hash(s["sha256"])
        and (s["attestation"] is None or is_hash(s["attestation"]))
        and type(s["complete"]) is bool,
        "incomplete section descriptor",
    )


def verify_intent(intent, *, published, upstream, registered, handoff):
    keys(
        intent,
        (
            "version",
            "analysis",
            "registered",
            "ledger",
            "audit",
            "fixture",
            "normalization",
            "family_policy",
            "language_counts",
            "exclusions",
            "custodian",
        ),
    )
    check(not set(upstream).intersection(co.PRIVATE_PINS), "public comparison required")
    seeds = co.verify_intent(upstream, registered=registered)
    check(
        is_hash(published)
        and digest(intent) == published
        and intent["version"] == VERSION
        and intent["registered"] == registered
        and intent["audit"] == upstream["audit"]
        and intent["analysis"] == analysis_id()
        and type(intent["fixture"]) is bool
        and all(is_hash(intent[k]) for k in ("custodian", "normalization", "family_policy")),
        "unregistered source audit",
    )
    registry = verify.REGISTRY.read_bytes()
    check(
        hashlib.sha256(registry).hexdigest() == intent["ledger"] == SOURCE_SHA256,
        "changed public benchmark ledger",
    )
    verify.audit(json.loads(registry))
    roles = {k: upstream[k] for k in co.ROLES}
    if upstream["stage"] == "confirmation":
        check(
            digest(handoff) == upstream["selection"]
            and handoff["selected"] == roles
            and handoff["protocol"] == selection.VERSION
            and handoff["shortlist"] == upstream["shortlist"]
            and handoff["matched_hours"] is True
            and handoff["review_required"] is True,
            "wrong development nomination",
        )
    else:
        check(
            digest(handoff) == upstream["previous"]
            and handoff["transfer"] == roles
            and handoff["stage"] == "confirmation"
            and handoff["approved_for_transfer"] is True
            and handoff["selection"] == upstream["selection"]
            and all(is_hash(handoff[k]) for k in ("protocol", "review_sha256")),
            "wrong transfer review",
        )
    keys(intent["language_counts"], decision.DOMAINS)
    check(all(positive(v) for v in intent["language_counts"].values()), "missing language stratum")
    keys(intent["exclusions"], EXCLUSIONS)
    for name, x in intent["exclusions"].items():
        _section(x, allow_empty=name == "teacher")
    return seeds


def preflight(intent, *, published, registered, handoff, lock, expected, release, sealed):
    public = {k: v for k, v in lock.items() if k not in co.PRIVATE_PINS}
    seeds = verify_intent(
        intent, published=published, upstream=public, registered=registered, handoff=handoff
    )
    co.verify_lock(lock, registered=registered, expected=expected)
    keys(release, ("intent", "comparison", "allocation", "sections", "reviewer"))
    check(
        is_hash(sealed)
        and digest(release) == sealed
        and release["intent"] == published
        and release["comparison"] == expected
        and is_hash(release["reviewer"])
        and release["reviewer"] != intent["custodian"]
        and (release["allocation"] is None or is_hash(release["allocation"])),
        "unapproved source review",
    )
    keys(release["sections"], SECTIONS)
    for descriptor in release["sections"].values():
        _section(descriptor)
    return seeds


def views(lock):
    """One metadata row per comparison. The documents themselves are counted only once."""
    for basis in decision.BASES:
        for seed in decision.SEEDS[lock["stage"]]:
            for role in co.ROLES:
                yield dict(
                    basis=basis,
                    seed=seed,
                    role=role,
                    variant=lock[role],
                    language=lock["language"],
                    language_views=[4096, 16384],
                    memory=lock["memory"],
                    prompts=lock["prompts"],
                    conditions=list(memory.CONDITIONS),
                )


def read(reader, name, spec, consume):
    """Authenticate a complete section before an aggregate can be returned."""
    h = hashlib.sha256()
    n = 0
    ended = False
    with reader(name) as lines:
        for line in lines:
            check(
                type(line) is bytes and 0 < len(line) <= 4096 and n < spec["count"],
                "missing or extra source record",
            )
            row = json.loads(line.decode("utf-8"))
            check(type(row) is dict and encode(row) == line, "noncanonical source metadata")
            h.update(line)
            consume(row)
            n += 1
        ended = True
    check(
        ended and n == spec["count"] and h.hexdigest() == spec["sha256"], "changed source inventory"
    )
