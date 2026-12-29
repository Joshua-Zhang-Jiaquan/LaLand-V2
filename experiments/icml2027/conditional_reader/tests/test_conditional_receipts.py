"""Generated inventories only. No development input files or live checkpoints."""

from copy import deepcopy

import numpy as np
import pytest

from bridge_probe.conditional import ConditionalIndex
from evaluation import development as dev, linked
from conditional_reader import development, panel, receipts, replay, report


def fake_row(index, support, n=4):
    route = index.compare_routes()
    changed = route.protected != route.lexical
    result = dict(
        tokens=n, prefix_pages=index.size, support=support, same_prediction=int(not changed)
    )
    for mode in panel.MODES:
        pair = list(getattr(route, mode))
        exact = int(mode == "protected" and changed)
        metrics = dict(
            first=1, exact=exact, masked_nll=0.25, causal_nll=0.6 - 0.1 * exact, first_nll=0.1
        )
        if "stale" in support:
            metrics["stale"] = 0
        result[mode] = dict(pair=pair, rank=panel.ranks(pair, support), score=metrics)
    return result


def synthetic():
    rng = np.random.default_rng(99)
    documents = []
    inputs = []
    short = 49
    for d, j, task in linked._inventory():
        x = rng.integers(0, 96, size=16384, dtype="<u4")
        rows = []
        anns = []
        start = 0
        idx = ConditionalIndex()
        for k in range(16):
            n = 3 if task == "math" and short else 4
            short -= int(n == 3)
            cut = 14432 + 128 * k
            support = {role: 8 + 8 * k + r * 256 for r, role in enumerate(panel.ROLES[task])}
            if task == "related":
                key = rng.choice(96, 16, replace=False)
                offset = support["anchor"] * 16
                x[offset : offset + 16] = key
                offset = support["reply"] * 16
                x[offset : offset + 8] = key[8:]
                x[cut - 8 : cut] = key[:8]
            anns.append(dict(answer=(cut, cut + n), evidence=[i * 16 for i in support.values()]))
        # Materialize all historical records before the first prefix commit.
        for k, ann in enumerate(anns):
            cut, end = ann["answer"]
            support = {
                role: p // 16 for role, p in zip(panel.ROLES[task], ann["evidence"], strict=True)
            }
            idx.extend(x[start:cut])
            rows.append(dict(query=k, **fake_row(idx, support, end - cut)))
            start = cut
        identity = dict(
            domain=linked.LANGUAGES[d], id=j, task=task, fingerprint=linked._fingerprint(x, anns)
        )
        inputs.append((identity, x, anns))
        documents.append(dict(identity, answers=rows))
    docs = rng.integers(0, 96, size=(2, 20, 16384), dtype="<u4")
    cases = []
    for d in range(2):
        for j in range(20):
            identity, prefixes, _, pos = panel.single_inputs(docs[d, j], d, j)
            scores = {}
            for name, x in zip(panel.CONDITIONS, prefixes, strict=True):
                idx = ConditionalIndex().extend(x)
                scores[name] = fake_row(idx, panel.single_support(name, pos, idx.size))
            cases.append(dict(identity=identity, scores=scores))
    return dict(linked=documents, single=cases), inputs, docs


def earlier(raw):
    prev = []
    for doc in raw["linked"]:
        records = []
        for row in doc["answers"]:
            r = row["lexical"]
            roles = panel.ROLES[doc["task"]]
            required = [r["rank"][k] for k in roles if k != "stale"]
            records.append(
                dict(
                    query=row["query"],
                    tokens=row["tokens"],
                    first_evidence=int(required[0] == 1),
                    reply_first=int(r["rank"].get("reply") == 1),
                    stale_first=int(r["rank"].get("stale") == 1),
                    first_required=int(1 in required),
                    selected=sum(int(x > 0) for x in required),
                    learned=deepcopy(r["score"]),
                )
            )
        prev.append(dict(doc, answers=records))
    trials = []
    for doc in raw["single"]:
        original = doc["scores"]["original"]["lexical"]
        trials.append(
            dict(
                doc["identity"],
                span=16384,
                first=original["score"]["first"],
                hit=int(original["rank"]["reply"] > 0),
                nll=original["score"]["first_nll"],
                stale=doc["scores"]["latest"]["lexical"]["score"]["stale"],
                **{
                    "exact" if name == "original" else name: row["lexical"]["score"]["exact"]
                    for name, row in doc["scores"].items()
                },
            )
        )
    return dict(linked=prev, trials=trials)


@pytest.fixture(scope="module")
def fixture():
    return synthetic()


def test_complete_receipt_and_independent_prefix_replay(tmp_path, fixture, monkeypatch):
    raw, inputs, docs = fixture
    with pytest.raises(ValueError):
        report.summarize(raw)
    monkeypatch.setattr(linked, "BINDINGS", linked._commitment(raw["linked"]))
    monkeypatch.setattr(linked, "documents", lambda *args: iter(inputs))
    monkeypatch.setattr(dev, "panel", lambda *args: docs)
    # The generated rows carry a local mock worker identity.
    code = dict(reader=report.digest("generated"))
    monkeypatch.setattr(receipts, "sources", lambda: code)
    worker = dict(world=2, device="H100", torch="synthetic", cuda="synthetic", precision="bf16")
    (tmp_path / "running").touch()
    sha = receipts.publish(tmp_path, receipts.EXPECTED, raw, worker, code)
    result = replay.readback(tmp_path, sha, data=tmp_path)
    overall = result["results"]["linked"]["overall"]["counts"]
    assert overall["queries"] == 512 and overall["tokens"] == 1999 and overall["changed_pair"] > 0
    assert overall["changed_pair"] == overall["exact_gains"] and overall["exact_losses"] == 0
    assert result["results"]["single"]["removed"]["counts"]["queries"] == 40
    with pytest.raises(ValueError):
        replay.readback(tmp_path, "a" * 64)
    (tmp_path / "000" / "rows.json").write_text("{}")
    with pytest.raises(ValueError):
        replay.readback(tmp_path, sha)


def test_earlier_comparator_and_corruption_checks(fixture):
    raw, _, _ = fixture
    reference = earlier(raw)
    replay.match_lexical(raw, reference)
    reference["linked"][0]["answers"][0]["learned"]["causal_nll"] += 0.1
    with pytest.raises(ValueError):
        replay.match_lexical(raw, reference)
    doc = raw["linked"][0]
    row = deepcopy(doc["answers"][0])
    row["protected"]["rank"]["reply"] = 12
    with pytest.raises(ValueError):
        report.verify_row(row, doc["task"])
    row = deepcopy(doc["answers"][0])
    row["protected"]["pair"][1] = row["prefix_pages"] - 1
    with pytest.raises(ValueError):
        report.verify_row(row, doc["task"])
    row = deepcopy(doc["answers"][0])
    row["protected"] = deepcopy(row["lexical"])
    row["protected"]["score"]["first_nll"] += 0.1
    with pytest.raises(ValueError):
        report.verify_row(row, doc["task"])


def test_pin_checks_and_worker_order(fixture):
    meta = dict(
        sha256=receipts.CHECKPOINT,
        source=receipts.TRAINER,
        step=512,
        tokens=268435456,
        recipe=dict(
            model="research",
            id=receipts.ARM,
            architecture=receipts.ARCH,
            router_weight=0.0,
            seed=42,
        ),
    )
    receipts.verify_sidecar(meta)
    for k, value in (("step", 513), ("sha256", "0" * 64), ("source", "1" * 64)):
        with pytest.raises(ValueError):
            receipts.verify_sidecar(dict(meta, **{k: value}))
    raw, _, _ = fixture
    parts = [
        dict(rank=i, world=2, linked=raw["linked"][i::2], single=raw["single"][i::2])
        for i in (1, 0)
    ]
    assert report.ordered(parts) == raw
    with pytest.raises(ValueError):
        report.ordered(parts[:1])
