"""Offline score replay. The custodian owns all stream access and authorization."""

from collections import Counter
import json

import numpy as np

from benchmark_adapters import compare
from benchmark_adapters.protocol import _read
from benchmarks.verify import check
from evaluation.long_context import digest, is_hash
from .preflight import preflight
from .paired import summarize


def cell_id(slot, seed, role, batch):
    """Private receipt address. A single external reference is reused across training seeds."""
    return f"{slot}/{seed if seed is not None else 'shared'}/{role}/{batch}"


def addresses(slots, seeds, roles):
    for slot in range(slots):
        for role in roles:
            for seed in (None,) if role == "qwen" else seeds:
                for batch in compare.BATCHES:
                    yield slot, seed, role, batch


def _check_evidence(evidence, expected, locked, slots, seeds, roles, external):
    check(
        digest(evidence) == expected and evidence["panel"] == locked,
        "untrusted score inventory",
    )
    receipts = evidence["cells"]
    required = {cell_id(*address) for address in addresses(slots, seeds, roles)}
    check(
        set(receipts) == required
        and all(
            is_hash(r["grade_sha256"])
            and (is_hash(r["official_sha256"]) if external else r["official_sha256"] is None)
            for r in receipts.values()
        ),
        "incomplete or invalid grading receipts",
    )
    return receipts


def _targets(lines, sources):
    # The existing grader validates the complete target stream and duplicate keys.
    # Keep only private digests to detect source, sampling-unit or answer drift.
    for line in lines:
        if sources is not None:
            row = _read(line)
            key = digest(row["source_id"])
            label = digest(row["references"])
            check(key not in sources, "duplicate source")
            sources[key] = (digest(row["cluster"]), label)
        yield line


def _grade(address, receipt, *, reader, variant, prepared, registry, registry_sha, sources):
    with reader(*address) as files:
        grade = compare.grade_cell(
            files["prediction"],
            registry=registry,
            trusted_sha256=registry_sha,
            variant=variant,
            prepared=prepared,
            requests=files["requests"],
            targets=_targets(files["targets"], sources),
            official_bytes=files.get("official_bytes"),
            official_sha256=receipt["official_sha256"],
        )
        check(digest(grade) == receipt["grade_sha256"], "changed private grade")
        return grade
    raise ValueError("reader suppressed a scoring error")


def _reduce(cells, seeds, roles):
    """Return counts and sufficient statistics in deterministic cluster order."""
    ref = cells[seeds[0], "candidate", 1]["scores"]
    counts = Counter(digest(v["cluster"]) for v in ref.values())
    index = {k: i for i, k in enumerate(sorted(counts))}
    n = np.array([counts[k] for k in index], dtype=np.float64)
    totals = np.zeros((len(n), len(seeds), len(compare.BATCHES), len(roles)), dtype=np.float64)
    for i, seed in enumerate(seeds):
        for j, batch in enumerate(compare.BATCHES):
            for k, role in enumerate(roles):
                scores = cells[None if role == "qwen" else seed, role, batch]["scores"]
                for case, value in scores.items():
                    check(value["cluster"] == ref[case]["cluster"], "sampling unit mismatch")
                    totals[index[digest(value["cluster"])], i, j, k] += value["credit"]
    return n, totals


def _reconcile(sources, prior, seen_ids, seen_clusters, repeated):
    if repeated:
        check(sources == prior, "changed sources, references or clusters across lengths")
    else:
        clusters = {c for c, _ in sources.values()}
        check(
            seen_ids.isdisjoint(sources) and seen_clusters.isdisjoint(clusters),
            "overlapping independent strata",
        )
        seen_ids.update(sources)
        seen_clusters.update(clusters)


def _score(*, reader, registry, intent, panel, slots, seeds, roles, plans, receipts):
    groups, disagreements = [], set()
    seen_ids, seen_clusters = set(), set()
    prior = None
    for slot, variant in enumerate(slots):
        cells, grades, sources = {}, {}, {}
        for _, seed, role, batch in addresses(1, seeds, roles):
            address = slot, seed, role, batch
            attested = receipts[cell_id(*address)]
            plan = plans[slot][seed if seed is not None else seeds[0]]
            tokenizer = plan["roles"][role]["tokenizer"]
            grade = _grade(
                address,
                attested,
                reader=reader,
                registry=registry,
                registry_sha=panel["registry"],
                variant=variant,
                prepared=panel["exports"][slot][tokenizer],
                sources=sources if not cells else None,
            )
            if role == "qwen":
                check(grade["post_training"] is None, "unregistered external training")
            if not cells:
                check(digest(sources) == panel["sampling"][slot], "changed sampling map")
                repeated = intent["pairing"] == "same_sources" and slot % len(intent["caps"]) != 0
                _reconcile(sources, prior, seen_ids, seen_clusters, repeated)
                prior = sources
            cells[seed, role, batch] = grade
            grades[seed, role, batch] = attested["grade_sha256"]
        for seed in seeds:
            plan = plans[slot][seed]

            def at_seed(mapping):
                return {
                    (role, batch): value
                    for (s, role, batch), value in mapping.items()
                    if s in (None, seed)
                }

            # Reuse the full checkpoint, timing and item-pair checks. Do not
            # expose free-form names, timing traces or the per-export intervals.
            verified = compare.review(
                at_seed(cells),
                plan=plan,
                trusted_sha256=digest(plan),
                attestations=at_seed(grades),
            )
            check(not verified["missing"], "missing paired grade")
            disagreements.update(verified["batch_disagreements"])
        groups.append(_reduce(cells, seeds, roles))
    return dict(
        suite=intent["suite"],
        track=intent["track"],
        basis=intent["basis"],
        fixture=intent["fixture"],
        pairing=intent["pairing"],
        metric=(
            "external_normalized_credit"
            if intent["kind"] == "external"
            else "internal_normalized_exact_answer"
        ),
        scope="diagnostic",
        batch_disagreements=sorted(disagreements),
        **summarize(groups, intent=intent, roles=roles, batches=compare.BATCHES, nseeds=len(seeds)),
    )


def review(
    intent,
    *,
    registered,
    upstream,
    handoff,
    panel,
    locked,
    registry,
    checkpoints,
    evidence,
    expected,
    reader,
):
    """Verify a complete frozen panel before invoking the custodian's lazy reader.

    All arguments except registry, the trusted digests and the reader are inert JSON
    metadata. Only the fixed-schema aggregate result is eligible for manual review.
    """
    try:
        # Freeze all metadata before passing control to any stream reader.
        intent, upstream, handoff, panel, evidence = json.loads(
            json.dumps([intent, upstream, handoff, panel, evidence], allow_nan=False)
        )
        seeds, slots, plans = preflight(
            intent,
            registered=registered,
            upstream=upstream,
            handoff=handoff,
            panel=panel,
            locked=locked,
            registry=registry,
            checkpoints=checkpoints,
        )
        roles = ("candidate", *sorted(intent["controls"]), "qwen")
        receipts = _check_evidence(
            evidence, expected, locked, len(slots), seeds, roles, intent["kind"] == "external"
        )
    except Exception:
        receipts = None
    if receipts is None:
        raise ValueError("benchmark metadata rejected before any private access")
    try:
        return _score(
            reader=reader,
            registry=registry,
            intent=intent,
            panel=panel,
            slots=slots,
            seeds=seeds,
            roles=roles,
            plans=plans,
            receipts=receipts,
        )
    except Exception:
        # Exit the exception handler first so error chains omit reader details.
        pass
    raise ValueError("private benchmark replay rejected")
