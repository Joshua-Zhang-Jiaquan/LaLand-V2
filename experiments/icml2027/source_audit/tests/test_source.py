"""Synthetic tags only. No privileged reader, raw text, tokens or model inference."""

from contextlib import contextmanager
from copy import deepcopy
import json
from math import ceil
import re
import pytest

from confirmation.tests.test_review import fixture as paired_fixture
from confirmation import contract as co, selection
from evaluation import capacity, decision, long_context as mem
from evaluation.long_context import digest as h
from source_audit import protocol as p
from source_audit.linkage import Linkage, validate
from source_audit.review import review, _pool, _language, _streams, _views


def row(name):
    return dict(
        source=h(["unit", name]),
        exact=h(["exact", name]),
        family=h(["family", name]),
        reviewed=True,
    )


def section(rows, name):
    return p.section(rows, attestation=h(["independent", name]), complete=True)


def load(stage="confirmation"):
    base = paired_fixture(stage)
    lock = base["lock"]
    handoff = base["previous"] or selection.score(
        base["nominees"], expected_sha256=lock["shortlist"]
    )
    arm = base["comparisons"]["positions"][0]["candidate"]
    pool = []
    for lang in mem.LANGUAGES:
        size = 16383
        count = 200 * sum(ceil(width / size) for width in mem.CAPS)
        for i, n in enumerate([size] * (count + 1) + [16384, 16384, 524288]):
            pool.append(dict(row([lang, i]), domain=lang, length=n))
    plan = capacity.allocation(pool, audit_sha256=lock["audit"])
    streams = []
    manifest = []
    for r, s in zip(arm["memory"], plan["constructed"], strict=True):
        assert (r["domain"], r["span"]) == (s["domain"], s["span"])
        fields = ("domain", "span", "source", "depth", "seed", "kind", "split")
        manifest.append(
            dict({k: r[k] for k in fields}, families=h(sorted(a["family"] for a in s["parts"])))
        )
        streams.append(
            dict(
                domain=r["domain"],
                span=r["span"],
                source=r["source"],
                prompt=r["prompt"],
                independent_source=r["source"],
                ordered_parts=h(s["parts"]),
            )
        )
    lock["memory"] = h(
        dict(
            protocol=mem.VERSION,
            kind="constructed",
            split="confirmation",
            audit=lock["audit"],
            tokenizer=lock["tokenizer"],
            rows=manifest,
        )
    )
    language = [
        dict(
            domain=r["domain"],
            length=16384,
            start=0,
            window=r["source"],
            source=h(["parent", i]),
            suffix=r["suffix"],
            exact=r["source"],
            family=r["family"],
            bytes=r["bytes"],
            reviewed=True,
        )
        for i, r in enumerate(arm["language"])
    ]
    sections = dict(pool=pool, language=language, streams=streams, views=list(p.views(lock)))
    sections.update({k: [row(k)] for k in p.EXCLUSIONS})
    # Repeated training exposure and an attested absence of teacher examples are legitimate.
    sections["training"].append(sections["pilot_training"][0])
    sections["teacher"] = []
    intent = dict(
        version=p.VERSION,
        analysis=p.analysis_id(),
        registered=lock["intent"],
        ledger=p.SOURCE_SHA256,
        audit=lock["audit"],
        fixture=True,
        normalization=h("normalization"),
        family_policy=h("dedup"),
        custodian=h("custodian"),
        language_counts={k: 3 for k in decision.DOMAINS},
        exclusions={k: section(sections[k], k) for k in p.EXCLUSIONS},
    )
    release = dict(
        intent=h(intent),
        comparison=h(lock),
        allocation=plan["sha256"],
        reviewer=h("reviewer"),
        sections={k: section(sections[k], k) for k in p.SECTIONS},
    )
    args = dict(
        intent=intent,
        published=h(intent),
        registered=lock["intent"],
        handoff=handoff,
        lock=lock,
        expected=h(lock),
        release=release,
        sealed=h(release),
    )
    return args, sections, plan


def reseal(args):
    args["published"] = args["release"]["intent"] = h(args["intent"])
    args["sealed"] = h(args["release"])


@pytest.fixture(scope="module")
def sample():
    return load()


def lazy(sections, calls):
    @contextmanager
    def reader(name):
        calls.append(name)
        yield (p.encode(r) for r in sections[name])

    return reader


def test_registered_pair_and_reuse(sample):
    args, sections, _ = sample
    calls = []
    result = review(**args, reader=lazy(sections, calls))
    diag = result["diagnostic"]
    assert result["fixture"] and result["review_required"] and "passed" not in result
    assert diag["status"] == "no_overlap_detected_in_attested_metadata"
    assert diag["confirmed"] == diag["unresolved_matches"] == []
    assert diag["missing_validation_evidence"] == diag["unverifiable_overlap"] == []
    assert calls == [*p.SECTIONS, *p.EXCLUSIONS]
    assert len(p.BENCHMARKS) == 20
    assert result["matched_views"] == 12
    assert result["language_documents"] == {k: 3 for k in decision.DOMAINS}
    assert diag["records"]["language"] == 12 and diag["records"]["assembled"] == 2000
    assert diag["records"]["unused_pool"] == 2
    assert diag["records"]["memory_member"] == 26400
    for lang in mem.LANGUAGES:
        assert result["constructed"][lang] == dict(
            by_span={str(n): 200 for n in mem.CAPS}, strictly_beyond_262144=100
        )
        assert result["natural"][lang]["eligible_at_min_length"]["16384"] == 3
        assert result["natural"][lang]["assigned_without_reuse"]["16384"] == 2
        assert result["natural"][lang]["assigned_without_reuse"]["524288"] == 1
    assert not re.search("[0-9a-f]{64}", json.dumps(result))


def test_transfer_has_separate_handoff(sample):
    args, _, _ = sample
    base = paired_fixture("transfer")
    lock = base["lock"]
    intent = dict(args["intent"], registered=lock["intent"])
    args = dict(
        args,
        intent=intent,
        registered=lock["intent"],
        lock=lock,
        expected=h(lock),
        handoff=base["previous"],
        release=dict(args["release"], comparison=h(lock)),
    )
    reseal(args)
    assert p.preflight(**args) == (45,)
    assert _views(list(p.views(lock)), Linkage(), lock) == 4
    args["handoff"]["approved_for_transfer"] = False
    with pytest.raises(ValueError):
        p.preflight(**args)


@pytest.mark.parametrize(
    "field",
    [
        "registered",
        "published",
        "sealed",
        "expected",
        "wrong_pair",
        "missing_suite",
        "empty_benchmark",
        "empty_teacher_unsigned",
        "case_keys",
        "unknown_source",
        "language_zero",
        "same_custodian",
        "unbound_manifest",
        "bad_assignment",
    ],
)
def test_no_early_read(sample, field):
    args = deepcopy(sample[0])
    intent, release = args["intent"], args["release"]
    if field in ("registered", "published", "sealed", "expected"):
        args[field] = h("stale")
    else:
        if field == "wrong_pair":
            args["handoff"]["selected"]["candidate"] = h("forged")
        if field == "missing_suite":
            del intent["exclusions"][p.BENCHMARKS[0]]
        if field == "empty_benchmark":
            intent["exclusions"][p.BENCHMARKS[0]] = section([], "none")
        if field == "empty_teacher_unsigned":
            intent["exclusions"]["teacher"]["attestation"] = None
        if field == "case_keys":
            intent["case_keys"] = h("forbidden")
        if field == "unknown_source":
            intent["analysis"] = h("changed")
        if field == "language_zero":
            intent["language_counts"]["qa"] = False
        if field == "same_custodian":
            release["reviewer"] = intent["custodian"]
        if field == "unbound_manifest":
            args["lock"]["memory"] = h("changed")
        if field == "bad_assignment":
            release["sections"]["pool"]["count"] = True
        reseal(args)
    calls = []
    with pytest.raises(ValueError, match="private source metadata rejected"):
        review(**args, reader=lazy({}, calls))
    assert calls == []


def test_missing_unresolved_and_positive_coexist(sample):
    args = deepcopy(sample[0])
    sections = sample[1].copy()
    excluded = args["intent"]["exclusions"]
    excluded["teacher"] = None
    excluded["benchmark_arc_easy"]["complete"] = False
    sections["training"] = [
        dict(row("hidden"), exact=sections["language"][0]["suffix"]),
        dict(row("overlap"), source=sections["pool"][0]["source"]),
    ]
    sections["development"] = [dict(row("dev"), family=sections["pool"][-1]["family"])]
    sections["benchmark_ruler"] = [
        dict(row("dev?"), family=sections["language"][1]["family"], reviewed=False)
    ]
    for name in ("training", "development", "benchmark_ruler"):
        excluded[name] = section(sections[name], name)
    reseal(args)
    calls = []
    result = review(**args, reader=lazy(sections, calls))
    diag = result["diagnostic"]
    assert diag["status"] == "confirmed_overlap"
    assert {"development", "natural", "training", "language"} <= {
        v for hit in diag["confirmed"] for v in hit["scopes"]
    }
    assert {hit["kind"] for hit in diag["confirmed"]} == {"source", "exact", "family"}
    assert diag["unresolved_matches"] == [
        dict(kind="family", matches=1, scopes=["benchmark_ruler", "language"])
    ]
    assert diag["missing_validation_evidence"] == ["teacher"]
    assert diag["unverifiable_overlap"] == ["benchmark_arc_easy", "benchmark_ruler"]
    assert "teacher" not in calls
    assert not re.search("[0-9a-f]{64}", json.dumps(result))


@pytest.mark.parametrize(
    "condition", ["unattested", "missing", "incomplete", "unreviewed", "reviewed"]
)
def test_family_only_needs_attested_review(condition):
    log = Linkage()
    x, y = row("english"), row("chinese")
    y["family"] = x["family"]
    log.attest("pool", section([x], "pool"))
    log.add("memory_member", x)
    receipt = section([y], "training")
    if condition == "missing":
        receipt = None
    if condition == "unattested":
        receipt["attestation"] = None
    if condition == "incomplete":
        receipt["complete"] = False
        y["family"] = h("other")
    if condition == "unreviewed":
        y["reviewed"] = False
    log.attest("training", receipt)
    if receipt is not None:
        log.add("training", y)
    result = log.summary()
    assert (
        result["status"]
        == {
            "unattested": "missing_validation_evidence",
            "missing": "missing_validation_evidence",
            "incomplete": "unverifiable_overlap",
            "unreviewed": "unverifiable_overlap",
            "reviewed": "confirmed_overlap",
        }[condition]
    )
    assert bool(result["confirmed"]) == (condition == "reviewed")
    assert bool(result["unresolved_matches"]) == (condition in ("unattested", "unreviewed"))


def test_lost_exact_or_unknown_family_never_assumed_disjoint():
    log = Linkage()
    r = dict(row("unmapped"), exact=None, family=None, reviewed=False)
    validate(r)
    log.add("benchmark_longbench", r)
    assert log.summary()["status"] == "unverifiable_overlap"
    with pytest.raises(ValueError):
        validate(r, panel=True)
    with pytest.raises(ValueError):
        validate(dict(r, reviewed=True))
    with pytest.raises(ValueError):
        validate(dict(row("x"), reviewed=1))


def test_unknown_review_can_still_match_exact():
    log = Linkage()
    r = row("first")
    log.add("language", r)
    log.add("training", dict(row("alias"), exact=r["exact"], family=None, reviewed=False))
    assert log.summary()["confirmed"] == [
        dict(scopes=["language", "training"], kind="exact", matches=1)
    ]
    assert log.summary()["unverifiable_overlap"] == ["training"]


@pytest.mark.parametrize(
    "kind",
    [
        "domain",
        "span",
        "ordered_parts",
        "reversed",
        "take",
        "independent",
        "source",
        "prompt",
        "extra",
    ],
)
def test_assembled_witness_rejects_substitution_even_after_new_signature(sample, kind):
    args, sections, plan = sample
    streams = sections["streams"].copy()
    first = streams[0] = streams[0].copy()
    if kind == "reversed":
        first["ordered_parts"] = h(plan["constructed"][0]["parts"][::-1])
    elif kind == "take":
        pieces = deepcopy(plan["constructed"][0]["parts"])
        pieces[0]["take"] -= 1
        pieces[1]["take"] += 1
        first["ordered_parts"] = h(pieces)
    elif kind == "domain":
        first["domain"] = "chinese"
    elif kind == "span":
        first["span"] = 65536
    elif kind == "independent":
        first["independent_source"] = h("forged")
    elif kind == "source":
        first["source"] = first["independent_source"] = h("forged source")
    else:
        first[kind] = h("forged")
    with pytest.raises(ValueError):
        _streams(streams, plan, Linkage(), args["lock"])


def test_lineage_gap_and_duplicate_streams(sample):
    args, sections, plan = sample
    streams = sections["streams"].copy()
    streams[0] = dict(streams[0], independent_source=None)
    log = Linkage()
    assert _streams(streams[:-1], plan, log, args["lock"]) is None
    assert log.missing == {"independent_assembly", "stream_lineage"}
    streams[1] = dict(
        streams[1], source=streams[0]["source"], independent_source=streams[0]["source"]
    )
    assert _streams(streams, plan, log := Linkage(), args["lock"]) is None
    assert log.summary()["status"] == "confirmed_overlap"
    assert "distinct_streams" in log.missing


def test_parent_capacity_and_ambiguous_duplicates(sample):
    args, sections, _ = sample
    pool = sections["pool"][:2]
    log = Linkage()
    assert _pool(pool, log, args["lock"], None) is None
    assert "constructed_capacity" in log.missing
    log = Linkage()
    assert _pool(pool + pool, log, args["lock"], None) is None
    assert log.summary()["status"] == "confirmed_overlap"
    with pytest.raises(ValueError):
        _pool([dict(pool[0], length=True)], log, args["lock"], None)
    with pytest.raises(ValueError):
        _pool(sections["pool"], log, args["lock"], h("different"))


@pytest.mark.parametrize(
    "field", ["window", "suffix", "bytes", "start", "length", "span", "reviewed", "domain"]
)
def test_language_commitment(sample, field):
    args, sections, _ = sample
    records = sections["language"].copy()
    first = records[0] = records[0].copy()
    first[field] = dict(
        window=h("other"),
        suffix=h("other"),
        bytes=499,
        start=True,
        length=16383,
        span=4096,
        reviewed=0,
        domain="it",
    )[field]
    with pytest.raises(ValueError):
        _language(records, Linkage(), args["lock"], args["intent"]["language_counts"])


def test_language_counts_and_duplicate_suffix(sample):
    args, sections, _ = sample
    records = sections["language"].copy()
    counts = args["intent"]["language_counts"]
    log = Linkage()
    _language(records[:-1], log, args["lock"], counts)
    assert "language_strata" in log.missing
    records[0] = dict(records[0], suffix=records[1]["suffix"])
    _language(records, log := Linkage(), args["lock"], counts)
    assert log.summary()["confirmed"] == [
        dict(scopes=["language", "language"], kind="exact", matches=1)
    ]


@pytest.mark.parametrize(
    "field",
    [
        "conditions",
        "prompts",
        "memory",
        "seed",
        "basis",
        "language_views",
        "role",
        "variant",
        "extra",
    ],
)
def test_views_are_controlled_reuse_only(sample, field):
    args, sections, _ = sample
    rows = sections["views"].copy()
    if field == "conditions":
        rows[0] = dict(rows[0], conditions=list(mem.CONDITIONS[:-1]))
    else:
        rows[0] = dict(rows[0], **{field: h("other")})
    with pytest.raises(ValueError):
        _views(rows, Linkage(), args["lock"])


def test_views_missing_or_duplicate(sample):
    args, sections, _ = sample
    rows = sections["views"]
    log = Linkage()
    assert _views(rows[:-1], log, args["lock"]) == 11
    assert log.summary()["status"] == "missing_validation_evidence"
    with pytest.raises(ValueError):
        _views([*rows[:-1], rows[0]], Linkage(), args["lock"])


@pytest.mark.parametrize(
    "failure",
    [
        "exception",
        "suppression",
        "duplicate_keys",
        "noncanonical",
        "count",
        "digest",
        "long",
        "nan",
        "path",
    ],
)
def test_ordered_reader_failure_never_discloses_private_values(sample, failure):
    args, sections, _ = sample
    calls = []

    @contextmanager
    def reader(name):
        calls.append(name)
        if failure == "exception":
            raise RuntimeError("example-private-name")
        if failure == "suppression":
            try:
                yield [b"example-private-name"]
            except Exception:
                pass
            return
        if failure == "count":
            yield [p.encode(sections["pool"][0])]
            return
        if failure == "digest":
            rows = sections["pool"]
            yield (p.encode(r) for r in reversed(rows))
            return
        payload = dict(
            duplicate_keys=b'{"k":1,"k":2}\n',
            noncanonical=b'{ "k":1}\n',
            long=b"a" * 4097,
            nan=b'{"x":NaN}\n',
            path=b'{"path":"example-private-name"}\n',
        )
        yield [payload[failure]]

    with pytest.raises(ValueError) as caught:
        review(**args, reader=reader)
    assert str(caught.value) == "private source metadata rejected"
    assert caught.value.__cause__ is caught.value.__context__ is None
    assert calls == ["pool"]


def test_cross_suite_aliases_are_all_counted_without_fit_self_matches():
    log = Linkage()
    item = row("alias")
    for name in (
        "language",
        "benchmark_mmlu",
        "benchmark_mmlu_pro",
        "development",
        "training",
        "pilot_training",
    ):
        log.attest(name, section([item], name))
        log.add(name, item)
    links = {
        tuple(match["scopes"]) for match in log.summary()["confirmed"] if match["kind"] == "exact"
    }
    assert ("benchmark_mmlu", "benchmark_mmlu_pro") in links
    assert ("benchmark_mmlu", "training") in links
    assert ("benchmark_mmlu_pro", "training") in links
    assert ("language", "training") in links
    assert ("pilot_training", "training") not in links
    assert len(links) == 14


def test_natural_capacity_survives_short_document_shortage(sample):
    from source_audit.review import _natural

    args, sections, _ = sample
    pool = sections["pool"][-3:]
    plan = _pool(pool, Linkage(), args["lock"], None)
    assert plan is None
    counts = _natural(pool, plan)
    assert counts["chinese"]["eligible_at_min_length"]["16384"] == 3
    assert counts["chinese"]["assigned_without_reuse"]["16384"] == 2
    assert counts["chinese"]["assigned_without_reuse"]["524288"] == 1
    assert _natural(pool + pool, plan) is None
