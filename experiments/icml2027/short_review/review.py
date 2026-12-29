"""Re-render each split offline and regrade its complete paired score inventory."""

from copy import deepcopy
import hashlib
from io import BytesIO

import numpy as np
from benchmark_adapters import compare
from benchmark_adapters.export import private_target
from benchmark_adapters.protocol import _read, private_credits
from benchmark_adapters.render import CHOICE, canonical, digest as sha256, render, text
from benchmark_review import paired, review as grid
from benchmarks.verify import check
from evaluation.long_context import digest, is_hash
from .preflight import preflight


def _witness(lines, variant, panel, counts):
    """Match the complete ordered inventory plus independent display and key witnesses."""
    name = variant.suite
    n, excluded = counts
    requests, targets = BytesIO(), BytesIO()
    seen, groups, duplicates = set(), set(), {}
    hashes = {k: hashlib.sha256() for k in ("inventory", "cases", "exclusions")}
    kept = 0
    for raw in lines:
        row = _read(raw)
        source, cluster = row["source_id"], row["cluster"]
        check(
            type(raw) is bytes
            and raw == canonical(row) + b"\n"
            and text(source)
            and text(cluster)
            and len(seen) < n
            and source not in seen,
            "changed source inventory",
        )
        seen.add(source)
        hashes["inventory"].update(canonical([source, cluster]) + b"\n")
        if "exclusion" in row:
            check(
                set(row) == {"source_id", "cluster", "exclusion"} and is_hash(row["exclusion"]),
                "missing exclusion evidence",
            )
            hashes["exclusions"].update(raw)
            continue
        check(
            set(row) == {"source_id", "cluster", "fields", "answer"}, "malformed normalized witness"
        )
        hashes["cases"].update(raw)
        request = render(variant, kept, row["fields"])
        target = private_target(request, source, cluster, row["answer"])
        prompt = digest(request["prompt"])
        identity = (cluster, digest(row["answer"]))
        check(
            duplicates.setdefault(prompt, identity) == identity,
            "duplicate prompt, different key or group",
        )
        requests.write(canonical(request) + b"\n")
        targets.write(canonical(target) + b"\n")
        groups.add(cluster)
        kept += 1
    check(
        len(seen) == n
        and kept == n - excluded
        and {k: h.hexdigest() for k, h in hashes.items()} == panel["sources"][name],
        "source evidence mismatch",
    )
    req, tar = requests.getvalue(), targets.getvalue()
    check(
        all(
            rec["export_sha256"] == sha256(req)
            and rec["targets_sha256"] == sha256(tar)
            and rec["count"] == kept
            and rec["clusters"] == len(groups)
            for rec in panel["exports"][name].values()
        ),
        "rendered prompt, label or cluster mismatch",
    )
    return req, tar, len(groups), kept - len(duplicates)


def _grade(files, receipt, variant, registry, panel, prepared, streams, repeated):
    prediction = files["prediction"]
    req, tar = streams
    check(
        type(prediction["eos"]) is int
        and (
            variant.suite in CHOICE
            or all(p["tokens"] != 0 or p["text"] == "" for p in prediction["predictions"])
        ),
        "invalid generation witness",
    )
    grade = compare.grade_cell(
        prediction,
        registry=registry,
        trusted_sha256=panel["registry"],
        variant=variant,
        prepared=prepared,
        requests=BytesIO(req),
        targets=BytesIO(tar),
        official_bytes=files.get("official_bytes"),
        official_sha256=receipt["official_sha256"],
    )
    check(digest(grade) == receipt["grade_sha256"], "changed grade")
    disagreements = 0
    if grade["kind"] == "external":
        # Even with a trusted external scorer, independently check every decision
        # and generation stop against the exact same request and key.
        plain = private_credits(
            prediction, spec=prediction["pin"], requests=BytesIO(req), targets=BytesIO(tar)
        )
        disagreements = sum(
            x["credit"] != grade["scores"][x["id"]]["credit"] for x in plain["items"]
        )
        check(not disagreements or variant.suite not in CHOICE, "literal-label scorer conflict")
        if variant.suite not in CHOICE:
            for row in prediction["predictions"]:
                # Independent normalization may differ from exact answer matching.
                # On one question the same decoder output must get the same credit.
                key = digest([row["id"], row["text"]])
                credit = grade["scores"][row["id"]]["credit"]
                check(
                    repeated.setdefault(key, credit) == credit, "inconsistent external math credit"
                )
    return grade, disagreements


def _summary(cells, seeds, roles, slot, weights, drift):
    counts, totals = grid._reduce(cells, seeds, roles)
    draws = paired._sample((counts, totals), weights, slot)
    denom = int(counts.sum())
    out = {}
    for j, batch in enumerate(compare.BATCHES):
        table = {}
        for k, role in enumerate(roles):
            actual = totals[:, :, j, k].sum(0) / denom
            absolute = paired._estimate(draws[:, j, k])
            instances = [(s, role, batch) for s in ((None,) if role == "qwen" else seeds)]
            record = dict(
                credit=absolute,
                full_credit_counts=[cells[a]["full_credit"] for a in instances],
                credit_sums=[float(v) for v in totals[:, :, j, k].sum(0)[: len(instances)]],
            )
            if cells[instances[0]]["kind"] == "external":
                record["changed_literal_credits"] = [int(drift[a]) for a in instances]

            if role == "qwen":
                check(np.all(actual == actual[0]), "reference repeated with different scores")
                record["shared_across_seeds"] = True
            else:
                record["by_seed"] = actual.tolist()
            if k:
                record["candidate_minus_role"] = paired._estimate(draws[:, j, 0] - draws[:, j, k])
            table[role] = record
        out[str(batch)] = table
    return out


def _suite(
    slot,
    variant,
    *,
    intent,
    reader,
    open_sources,
    panel,
    seeds,
    roles,
    plans,
    receipts,
    registry,
    weights,
):
    name = variant.suite
    n, excluded = intent["counts"][name]
    with open_sources(name) as raw:
        req, tar, clusters, duplicates = _witness(raw, variant, panel, (n, excluded))
    cells, attest, drift, repeated = {}, {}, {}, {}
    for _, seed, role, batch in grid.addresses(1, seeds, roles):
        address = (slot, seed, role, batch)
        rec = receipts[grid.cell_id(*address)]
        token = plans[seed if seed is not None else seeds[0]]["roles"][role]["tokenizer"]
        with reader(*address) as files:
            grade, delta = _grade(
                files,
                rec,
                variant,
                registry,
                panel,
                panel["exports"][name][token],
                (req, tar),
                repeated,
            )
            if role == "qwen":
                check(grade["post_training"] is None, "external post receipt")
            key = seed, role, batch
            cells[key] = grade
            attest[key] = rec["grade_sha256"]
            drift[key] = delta
    inconsistent = set()
    for seed in seeds:

        def at_seed(mapping):
            return {(r, b): v for (s, r, b), v in mapping.items() if s in (None, seed)}

        audited = compare.review(
            at_seed(cells),
            plan=plans[seed],
            trusted_sha256=digest(plans[seed]),
            attestations=at_seed(attest),
        )
        check(not audited["missing"], "missing scores")
        inconsistent.update(audited["batch_disagreements"])
    first = next(iter(cells.values()))
    return dict(
        suite=name,
        split=first["split"],
        metric=first["metric"],
        source_rows=n,
        excluded_rows=excluded,
        evaluated=n - excluded,
        independent_units=clusters,
        duplicate_prompts=duplicates,
        batch_disagreements=sorted(inconsistent),
        external_credit_differs_from_literal=(
            any(drift.values()) if intent["kind"] == "external" else None
        ),
        batches=_summary(cells, seeds, roles, slot, weights, drift),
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
    sources,
    evidence,
    expected,
    open_sources,
    reader,
):
    """Replay only under separate authorization. No identifiers or official metric keys leave."""
    try:
        intent, panel, evidence = deepcopy((intent, panel, evidence))
        seeds, variants, plans = preflight(
            intent,
            registered=registered,
            upstream=upstream,
            handoff=handoff,
            panel=panel,
            locked=locked,
            registry=registry,
            sources=sources,
            checkpoints=checkpoints,
        )
        roles = ("candidate", *sorted(intent["controls"]), "qwen")
        receipts = grid._check_evidence(
            evidence, expected, locked, len(variants), seeds, roles, intent["kind"] == "external"
        )
    except Exception:
        receipts = None
    if receipts is None:
        raise ValueError("short-panel metadata rejected before witness access")
    try:
        weights = paired._counts(
            np.random.default_rng([paired.SEED, 0]), paired.DRAWS, len(seeds)
        ) / len(seeds)
        reports = [
            _suite(
                i,
                v,
                intent=intent,
                reader=reader,
                open_sources=open_sources,
                panel=panel,
                seeds=seeds,
                roles=roles,
                plans=plans[i],
                receipts=receipts,
                registry=registry,
                weights=weights,
            )
            for i, v in enumerate(variants)
        ]
        result = dict(
            fixture=intent["fixture"],
            review_required=True,
            scope="short_panel_diagnostic",
            source_provenance_verified_here=False,
            model_execution_verified_here=False,
            basis=intent["basis"],
            track=intent["track"],
            kind=intent["kind"],
            control=intent["control"],
            efficient=intent["efficient"],
            seeds=list(seeds),
            conditional_on_single_seed=len(seeds) == 1,
            draws=paired.DRAWS,
            coverage=intent["coverage"],
            all_rows_included=all(not r["excluded_rows"] for r in reports),
            suites=reports,
        )
        digest(result)
        return result
    except Exception:
        pass
    raise ValueError("private short-panel replay rejected")
