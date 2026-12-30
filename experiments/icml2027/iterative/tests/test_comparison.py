"""Invented measurements only. No private panels or external model files."""

from copy import deepcopy

import pytest

from iterative import comparison as c


def test_pinned_snapshot(tmp_path, monkeypatch):
    # Check the actual shard verifier with tiny replacement bytes.
    monkeypatch.setattr(c, "verify_metadata", lambda root: None)
    monkeypatch.setattr(c, "SHARDS", {"one.safetensors": dict(size=3, sha256=c.digest("x"))})
    (tmp_path / c.snapshot.INDEX).write_text("{}")
    with pytest.raises(ValueError, match="missing"):
        c.verify_snapshot(tmp_path)
    (tmp_path / "one.safetensors").write_text('"x"')
    base = c.verify_snapshot(tmp_path)
    assert base["model"] == "Qwen/Qwen3.5-9B-Base"
    assert base["revision"] == "68c46c4b3498877f3ef123c856ecfde50c39f404"
    (tmp_path / "one.safetensors").write_text('"y"')
    with pytest.raises(ValueError, match="differs"):
        c.verify_snapshot(tmp_path)


def test_contexts():
    assert c.rope(1024) == c.rope(262144)
    assert c.rope(524288) == dict(
        c.rope(262144), rope_type="yarn", factor=2, original_max_position_embeddings=262144
    )
    with pytest.raises(ValueError):
        c.rope(262145)
    assert set.union(*(set(x) for x in c.FAMILIES.values())) == c.SUITES
    assert sum(map(len, c.FAMILIES.values())) == len(c.SUITES)


@pytest.fixture()
def pair(monkeypatch):
    ref = dict(model=c.MODEL, revision=c.REVISION, checkpoint=c.digest("ref"))
    monkeypatch.setattr(c, "verify_snapshot", lambda root: ref)
    lock = dict(
        version="qwen9b-v1",
        qwen=ref,
        candidate=c.digest("small"),
        candidate_tokenizer=c.snapshot.NEX,
        source=c.SOURCE_SHA256,
        candidate_parameters=100,
        qwen_parameters=200,
        panels={},
        workloads={k: c.digest(k) for k in c.CELLS},
        **{
            k: c.digest(k)
            for k in (
                "prompts",
                "scorers",
                "exclusions",
                "output_limits",
                "contamination",
                "isolated_execution",
                "hardware",
                "loader",
            )
        },
    )
    lock["validation"] = {
        str(cap): dict(
            rope=c.rope(cap),
            positions=cap,
            finite=True,
            cache_parity=True,
            checkpoint=ref["checkpoint"],
            receipt=c.digest(cap),
            loader=lock["loader"],
        )
        for cap in (c.NATIVE, c.EXTENDED)
    }
    results = {}
    for role in c.ROLES:
        candidate = role == "candidate"
        panels = {}
        for suite in c.SUITES:
            cases = {
                c.digest(i): dict(
                    prompt=c.digest([i, suite]),
                    target=c.digest(i),
                    target_bytes=i + 1,
                    cluster=c.digest(i // 2),
                    positions={
                        r: c.EXTENDED if suite == "retrieval_524k" else 4096 for r in c.ROLES
                    },
                    distance={r: c.NATIVE + 1 for r in c.ROLES},
                )
                for i in range(24)
            }
            lock["panels"][suite] = c.digest(cases)
            panels[suite] = {
                k: dict(case=v, value=float(candidate != (suite in c.TEXT)))
                for k, v in cases.items()
            }
        results[role] = dict(
            scores=panels,
            status="complete",
            checkpoint=lock["candidate"] if candidate else ref["checkpoint"],
            timings={
                k: dict(
                    hardware=lock["hardware"],
                    workload=lock["workloads"][k],
                    cap=cap,
                    batch=batch,
                    scope="end_to_end",
                    requests=16,
                    correct=8,
                    gpus=2,
                    peak_bytes=100,
                    ttft=0.3,
                    p50=0.5,
                    p95=1.0,
                    seconds=4 if candidate else 8,
                )
                for k, (cap, batch) in c.CELLS.items()
            },
        )
    for row in results.values():
        row["lock"] = c.digest(lock)
    return lock, results


def review(lock, results):
    return c.review(
        lock, results, registered=c.digest(lock), expected=c.digest(results), folder=None
    )


def test_equal_work_and_language_bytes(pair):
    report = review(*pair)
    assert report["status"] == "passed"
    assert report["families"]["language"]["gain"] == pytest.approx(24 / 300 / c.math.log(2))
    assert report["families"]["knowledge"]["clusters"] == 12
    assert report["costs"]["524288/8"]["candidate"]["gpu_seconds_per_correct"] == 1
    assert report["costs"]["262144/1"]["speedup"] == 2


@pytest.mark.parametrize("variant", ["failed", "missing", "partial", "failed_cell"])
def test_unresolved(pair, variant):
    lock, rows = pair
    if variant == "failed":
        rows["qwen"]["status"] = "failed"
    if variant == "missing":
        rows.pop("qwen")
    if variant == "failed_cell":
        rows["qwen"]["timings"]["524288/8"] = {"status": "oom"}
    if variant == "partial":
        rows["qwen"]["timings"].pop("262144/8")
    assert review(lock, rows)["status"] == "unresolved"


@pytest.mark.parametrize("field,value", [("peak_bytes", 101), ("seconds", 4.01)])
def test_no_pooling_speed_or_peak(pair, field, value):
    lock, rows = pair
    rows["candidate"]["timings"]["524288/1"][field] = value
    assert review(lock, rows)["status"] == "missed"


def test_holm_required(pair):
    lock, rows = pair
    for i, item in enumerate(rows["candidate"]["scores"]["humaneval_plus"].values()):
        item["value"] = int(i < 12)
    report = review(lock, rows)
    assert report["families"]["coding"]["gain"] > 0
    # Only six independent clusters favor the candidate. Make a second family just as weak.
    for i, item in enumerate(rows["candidate"]["scores"]["retrieval_524k"].values()):
        item["value"] = int(i < 10)
    for i, item in enumerate(rows["candidate"]["scores"]["humaneval_plus"].values()):
        item["value"] = int(i < 10)
    report = review(lock, rows)
    assert report["status"] == "missed"
    assert report["families"]["coding"]["p"] < 0.05 < report["families"]["coding"]["holm"]


@pytest.mark.parametrize("change", ["rope", "target", "distance", "gpu", "missing", "ttft"])
def test_reject_mismatch(pair, change):
    lock, rows = pair
    ref = rows["qwen"]
    if change == "rope":
        lock["validation"]["524288"]["rope"]["factor"] = 4
    if change == "target":
        ref["scores"]["english"][c.digest(0)]["case"]["target"] = c.digest(99)
    if change == "distance":
        for role in c.ROLES:
            scores = rows[role]["scores"]["retrieval_524k"]
            scores[c.digest(0)]["case"]["distance"]["qwen"] = c.NATIVE
        lock["panels"]["retrieval_524k"] = c.digest({k: v["case"] for k, v in scores.items()})
        for row in rows.values():
            row["lock"] = c.digest(lock)
    if change == "gpu":
        ref["timings"]["524288/8"]["gpus"] = 1
    if change == "missing":
        values = ref["scores"]["math"]
        values.pop(next(iter(values)))
    if change == "ttft":
        ref["timings"]["262144/1"]["ttft"] = None
    with pytest.raises(ValueError):
        review(lock, rows)


def test_lock_and_execution_immutable(pair):
    lock, rows = pair
    altered = deepcopy(lock)
    altered.pop("contamination")
    with pytest.raises(ValueError, match="untrusted plan"):
        c.preflight(altered, registered=c.digest(lock), folder=None)
    with pytest.raises(ValueError, match="untrusted results"):
        c.review(lock, rows, registered=c.digest(lock), expected=c.digest({}), folder=None)


@pytest.mark.parametrize("field", ["finite", "cache_parity", "receipt"])
def test_independent_probe(pair, field):
    lock, _ = pair
    lock["validation"]["524288"][field] = (
        lock["validation"]["262144"][field] if field == "receipt" else False
    )
    with pytest.raises(ValueError):
        c.preflight(lock, registered=c.digest(lock), folder=None)


def test_each_domain_must_improve(pair):
    lock, rows = pair
    for value in rows["candidate"]["scores"]["qa"].values():
        value["value"] = 1
    report = review(lock, rows)
    assert report["families"]["language"]["passed"]
    assert report["status"] == "missed"
