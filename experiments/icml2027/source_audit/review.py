"""Custodian-operated replay over authenticated metadata only. No raw text or token reader."""

from collections import Counter
import copy
from data import check
from confirmation import contract as co
from evaluation import capacity, decision, long_context as memory
from evaluation.long_context import digest, is_hash
from . import protocol as p
from .linkage import BASE, Linkage, validate


def _pool(rows, log, lock, allocation):
    """Reproduce selection from the closed eligible universe before checking the streams."""
    data = []
    for r in rows:
        p.keys(r, (*BASE, "domain", "length"))
        validate(r, panel=True)
        check(
            r["domain"] in memory.LANGUAGES
            and type(r["length"]) is int
            and 1024 <= r["length"] <= 1048576,
            "invalid eligible source",
        )
        data.append({k: r[k] for k in ("domain", "length", "source", "family")})
    plan = None
    if rows and all(len({r[k] for r in rows}) == len(rows) for k in ("source", "family")):
        try:
            plan = capacity.allocation(data, audit_sha256=lock["audit"])
        except ValueError as e:
            if str(e) != "insufficient independent short documents":
                raise
            log.missing.add("constructed_capacity")
    natural = constructed = set()
    if plan is not None:
        if allocation is None:
            log.missing.add("allocation")
        else:
            check(plan["sha256"] == allocation, "changed deterministic allocation")
        natural = {r["source"] for r in plan["natural"]}
        constructed = {part["source"] for r in plan["constructed"] for part in r["parts"]}
        check(natural.isdisjoint(constructed), "mixed cohorts")
    for r in rows:
        key = r["source"]
        if plan is None:
            scope = "unallocated_pool"
        elif key in natural:
            scope = "natural"
        elif key in constructed:
            scope = "memory_member"
        else:
            scope = "unused_pool"
        log.add(scope, r)
    return plan


def _language(rows, log, lock, counts):
    records = []
    for r in rows:
        p.keys(r, (*BASE, "domain", "length", "start", "window", "suffix", "bytes"))
        validate(r, panel=True)
        check(
            r["domain"] in counts
            and p.positive(r["length"])
            and type(r["start"]) is int
            and r["start"] >= 0
            and r["start"] + 16384 <= r["length"]
            and p.positive(r["bytes"])
            and all(is_hash(r[k]) for k in ("window", "suffix"))
            and r["window"] != r["suffix"]
            and r["exact"] != r["suffix"]
            and (r["length"] == 16384) == (r["exact"] == r["window"]),
            "invalid language evidence",
        )
        log.add("language", r, fragments=(r["window"], r["suffix"]))
        records.append(
            dict(
                domain=r["domain"],
                source=r["window"],
                family=r["family"],
                suffix=r["suffix"],
                span=16384,
                tokens=256,
                bytes=r["bytes"],
            )
        )
    observed = Counter(r["domain"] for r in records)
    if observed != Counter(counts):
        log.missing.add("language_strata")
    elif all(len({r[k] for r in records}) == len(records) for k in ("source", "family", "suffix")):
        check(decision.language_inventory(records) == lock["language"], "changed causal inventory")
    return {k: observed[k] for k in decision.DOMAINS}


def _streams(rows, plan, log, lock):
    for r in rows:
        p.keys(r, ("domain", "span", "ordered_parts", "source", "independent_source", "prompt"))
        check(
            type(r["span"]) is int
            and r["span"] in memory.CAPS
            and r["domain"] in memory.LANGUAGES
            and all(is_hash(r[k]) for k in ("source", "prompt", "ordered_parts")),
            "invalid assembled witness",
        )
        if r["independent_source"] is None:
            log.missing.add("independent_assembly")
        else:
            check(r["independent_source"] == r["source"], "independent assembly mismatch")
        log.stream(r["source"])
    if plan is None or len(rows) != len(plan["constructed"]):
        log.missing.add("stream_lineage")
        return None
    inventory = []
    for r, stream in zip(rows, plan["constructed"], strict=True):
        parts = stream["parts"]
        check(
            (r["domain"], r["span"]) == (stream["domain"], stream["span"])
            and sum(x["take"] for x in parts) == r["span"]
            and digest(parts) == r["ordered_parts"],
            "substituted, reordered or truncated stream",
        )
        inventory.append(
            dict(
                domain=r["domain"],
                span=r["span"],
                source=r["source"],
                members=[x["family"] for x in parts],
            )
        )
    if len({r["source"] for r in rows}) != len(rows):
        log.missing.add("distinct_streams")
        return None
    manifest, locations, _ = co.memory_design(inventory, lock)
    prompts = {r["source"]: r["prompt"] for r in rows}
    check(len(set(prompts.values())) == len(rows), "repeated memory prompt")
    merged = [
        dict(
            **r,
            gap=locations[r["source"]][0],
            latest_gap=locations[r["source"]][1],
            prompt=prompts[r["source"]],
        )
        for r in manifest["rows"]
    ]
    check(co.prompt_id(merged) == lock["prompts"], "prompt or distance substitution")
    results = {}
    for d in memory.LANGUAGES:
        language = [r for r in merged if r["domain"] == d]
        lengths = {}
        for n in memory.CAPS:
            bins = Counter(r["depth"] for r in language if r["span"] == n)
            check(bins == Counter({i: 20 for i in range(10)}), "missing depth stratum")
            lengths[str(n)] = sum(bins.values())
        far = [r for r in language if r["gap"] > memory.FAR]
        check(
            len(far) == 100 and all(r["span"] == 524288 and r["depth"] >= 5 for r in far),
            "invalid strict distance subset",
        )
        results[d] = dict(by_span=lengths, strictly_beyond_262144=len(far))
    return results


def _natural(rows, plan):
    """A shortage of short fragments does not rule out a natural-language cohort."""
    if not rows or any(
        len({r[k] for r in rows}) != len(rows) for k in ("source", "family", "exact")
    ):
        return None
    results = {}
    for d in memory.LANGUAGES:
        eligible = {
            str(n): sum(r["domain"] == d and r["length"] >= n for r in rows) for n in memory.CAPS
        }
        assigned = capacity.longest_first(eligible)
        if plan is not None:
            counts = Counter(r["span"] for r in plan["natural"] if r["domain"] == d)
            check(
                eligible == plan["eligible"][d]
                and assigned == {str(n): counts[n] for n in memory.CAPS},
                "natural cohort disagreement",
            )
        results[d] = dict(eligible_at_min_length=eligible, assigned_without_reuse=assigned)
    return results


def _views(rows, log, lock):
    expected = {digest(item) for item in p.views(lock)}
    if len(rows) < len(expected):
        log.missing.add("matched_views")
    seen = set()
    for r in rows:
        identity = digest(r)
        check(
            identity not in seen and identity in expected,
            "duplicated or changed comparison view",
        )
        seen.add(identity)
    return len(seen)


def _review(intent, reader, pins):
    p.preflight(intent, **pins)
    lock = pins["lock"]
    release = pins["release"]
    log = Linkage()

    def section(name):
        spec = release["sections"][name]
        log.attest(name, spec)
        rows = []
        if spec is not None:
            p.read(reader, name, spec, rows.append)
        return rows

    pool = section("pool")
    plan = _pool(pool, log, lock, release["allocation"])
    natural = _natural(pool, plan)
    del pool
    counts = _language(section("language"), log, lock, intent["language_counts"])
    controlled = _streams(section("streams"), plan, log, lock)
    del plan
    matched = _views(section("views"), log, lock)
    for name in p.EXCLUSIONS:
        spec = intent["exclusions"][name]
        log.attest(name, spec)
        if spec is None:
            continue

        def consume(row):
            p.keys(row, BASE)
            validate(row)
            log.add(name, row)

        p.read(reader, name, spec, consume)
    return dict(
        version=p.VERSION,
        stage=lock["stage"],
        fixture=intent["fixture"],
        review_required=True,
        diagnostic=log.summary(),
        natural=natural,
        constructed=controlled,
        language_documents=counts,
        matched_views=matched,
    )


def review(intent, *, reader, **pins):
    """Reject tampering without propagating any private exception details."""
    try:
        return _review(copy.deepcopy(intent), reader, copy.deepcopy(pins))
    except Exception:
        pass
    raise ValueError("private source metadata rejected")
