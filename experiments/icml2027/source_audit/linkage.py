"""Disjointness diagnostics. Source IDs, exact token hashes and family tags stay private."""

from collections import Counter
from data import check
from evaluation.long_context import is_hash
from .protocol import FIT

BASE = ("source", "exact", "family", "reviewed")
_POOL = ("natural", "memory_member", "unused_pool", "unallocated_pool")


def validate(r, *, panel=False):
    check(
        type(r["reviewed"]) is bool
        and is_hash(r["source"])
        and all(
            is_hash(r[k]) or (not r["reviewed"] and not panel and r[k] is None)
            for k in ("exact", "family")
        ),
        "invalid provenance",
    )


class Linkage:
    """Keep the smaller inventories in memory. Training exposure is checked in one pass."""

    def __init__(self):
        self.missing = set()
        self.unverified = set()
        self.positive = Counter()
        self.possible = Counter()
        self.indices = {tag: {} for tag in ("source", "exact", "family")}
        self.counts = Counter()
        self.attested = set()

    def attest(self, name, spec):
        if spec is None or spec["attestation"] is None:
            self.missing.add(name)
        else:
            self.attested.add(name)
        if spec is not None and not spec["complete"]:
            self.unverified.add(name)

    def add(self, scope, row, *, fragments=()):
        if not row["reviewed"]:
            self.unverified.add(scope)
        tags = {("source", row["source"]), ("exact", row["exact"]), ("family", row["family"])}
        tags.update(("exact", h) for h in fragments)
        receipt = "pool" if scope in _POOL else scope
        self._add(scope, tags, row["reviewed"] and receipt in self.attested)

    def stream(self, sha):
        self._add("assembled", {("exact", sha)}, True)

    def _add(self, scope, tags, reviewed):
        self.counts[scope] += 1
        for tag, value in tags:
            if value is None:
                continue
            earlier = self.indices[tag].get(value, ())
            for origin, certified in earlier:
                key = (*sorted((origin, scope)), tag)
                if tag == "family" and not (reviewed and certified):
                    self.possible[key] += 1
                else:
                    self.positive[key] += 1
            # Retain all distinct non-training scopes sharing an identity.
            # A repeated training exposure may be a real match, but it cannot
            # establish a second match against another training record.
            if scope not in FIT:
                if not earlier:
                    self.indices[tag][value] = ((scope, reviewed),)
                elif (scope, True) not in earlier:
                    origins = dict(earlier)
                    origins[scope] = reviewed
                    self.indices[tag][value] = tuple(origins.items())

    def summary(self):
        def describe(counter):
            return [
                dict(scopes=[a, b], kind=tag, matches=n)
                for (a, b, tag), n in sorted(counter.items())
            ]

        if self.positive:
            status = "confirmed_overlap"
        elif self.missing:
            status = "missing_validation_evidence"
        elif self.unverified or self.possible:
            status = "unverifiable_overlap"
        else:
            status = "no_overlap_detected_in_attested_metadata"
        return dict(
            status=status,
            confirmed=describe(self.positive),
            unresolved_matches=describe(self.possible),
            missing_validation_evidence=sorted(self.missing),
            unverifiable_overlap=sorted(self.unverified),
            records=dict(self.counts),
        )
