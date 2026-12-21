import json
import random
from argparse import Namespace

import pytest
import torch

from laland.checkpoints import protocol, save_snapshot
from laland.config import recipe
from laland.data import MARK, Corpus, build, encode, spans
from laland.evaluate import evaluate, gate
from laland.fixture import rows
from laland.objective import eligible
from laland.packing import Example, Sampler
from laland.schedule import allocate, verify
from laland.train import small_run, train


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")
    build(root, rows(), "fixture", size="tiny", fixture=True)
    return Corpus(root, verify=True)


def test_schedule_and_fallback():
    c = recipe()
    verify(c)
    for cap in (65536, 131072, 524288, 1048576):
        jobs = list(allocate(c, cap))
        assert (len(jobs), sum(r["inputs"] for r in jobs)) == (45805, 29999759360)
        assert max(r["context"] for r in jobs) == cap
        assert jobs[35999]["head_lr"] == "0" and jobs[36000]["backbone_frozen"]
        assert jobs[36499]["teacher_source"] == "same_scan"
        assert jobs[36500]["teacher_source"] == "frozen_A_to_27"
        if cap == 1048576:
            assert sum(r["linked_streams"] * r["context"] for r in jobs) == 3256877056
            assert sum(r["streams"] for r in jobs if r["context"] == cap) == 244


def test_bpe_and_qa(corpus):
    tok = corpus.tok
    text = "中文 π = 3.14 🎲"
    assert tok.decode(tok.encode(text).ids) == text
    src = "qa_llama_nemotron_messages"
    ids, mask = encode(
        tok, list(spans(src, dict(question=text, answer="42", reasoning_content="6*7")))
    )
    assert not any(mask[: ids.index(MARK["reasoning"]) + 1])
    assert any(mask[ids.index(MARK["reasoning"]) + 1 : ids.index(MARK["answer"])])
    assert not mask[-1]
    for p, n in eligible(Example(ids, mask), 1, random.Random(1)):
        assert all(mask[p : p + n])
    with pytest.raises(ValueError):
        list(spans(src, {"text": "unclear QA"}))
    with pytest.raises(ValueError):
        list(spans("code_repo_list", {"text": "ignored"}))


def test_sampler_and_offsets(corpus):
    c = recipe("tiny")
    small_run(c)
    sampler = Sampler(corpus, c["training"])
    for row in allocate(c, 1048576):
        snapshot = sampler.state()
        a = sampler.batch(row)
        assert sum(len(ex.ids) for ex in a) == row["inputs"]
        if row["linked_streams"]:
            assert len(a) == 1
            ex = a[0]
            for p, offsets in ex.answers.items():
                assert all(0 <= i < p for i in offsets)
                assert ex.mask[p]
                assert ex.ids[p : p + 8] == ex.ids[offsets[0] : offsets[0] + 8]
        else:
            assert all(not ex.mask[0] for ex in a)
        assert sum(sampler.used[row["stage"]].values()) == row["inputs"] * row["local_step"]
    assert snapshot["cursor"]


@pytest.mark.parametrize(("length", "step"), [(131072, 45000), (524288, 45500)])
def test_gates(length, step):
    student = dict(
        run_id="run",
        size="1b",
        step=step,
        manifest="corpus",
        variant="full",
        sha256="a" * 64,
        reference_sha256="b" * 64,
    )
    reference = dict(student, step=42000, sha256="b" * 64, reference_sha256=None)
    rows = [
        dict(
            source=src,
            depth=(i + 0.5) / 10,
            eligible=True,
            finite=True,
            supports=1,
            hits=int(i < 7),
            full=int(i < 5),
            removed=int(i < 4),
        )
        for i in range(10)
        for src in ["en_cc", "zh_cc"]
    ]
    r = dict(
        identity=student,
        reference=reference,
        protocol=protocol(length),
        fixture=False,
        reference_nll=dict(en_cc=2, zh_cc=3),
        nll=dict(en_cc=2.04, zh_cc=3),
        retrieval=dict(length=length, keys=1, trials=rows),
        million_dry_run=True,
    )
    assert gate(r, student, length)
    assert gate(dict(r, million_dry_run=False), student, length) == (length == 131072)
    assert not gate(dict(r, protocol=dict(r["protocol"], seed=7)), student, length)
    assert not gate(dict(r, reference=dict(reference, sha256="c" * 64)), student, length)
    for field, value in [
        ("size", "pilot"),
        ("run_id", "another"),
        ("sha256", "d" * 64),
        ("variant", "mlp"),
    ]:
        assert not gate(r, dict(student, **{field: value}), length)
    assert not gate(dict(r, nll=dict(en_cc=float("nan"), zh_cc=3)), student, length)
    assert not gate(dict(r, nll=dict(en_cc=2, zh_cc=3.061)), student, length)
    rows[0]["hits"] = 0
    assert not gate(r, student, length)
    assert not gate({}, student, length)


def test_retention(tmp_path):
    for i in range(1, 7):
        save_snapshot(tmp_path, dict(step=i, run_id="abc"), i in (1, 4), 2)
    assert sorted(p.name for p in tmp_path.glob("*.pt")) == [
        f"step-{i:05}.pt" for i in (1, 4, 5, 6)
    ]
    with pytest.raises(ValueError):
        save_snapshot(tmp_path, dict(step=7, run_id="other"), False, 2)
    with pytest.raises(FileExistsError):
        save_snapshot(tmp_path, dict(step=6, run_id="abc"), False, 2)


def test_baseline_live_updates(corpus):
    from laland.objective import plan

    c = recipe("tiny")
    small_run(c)
    sampler = Sampler(corpus, c["training"])
    for row in allocate(c, 1048576, "baseline"):
        assert not row["backbone_frozen"] and float(row["backbone_lr"]) > 0
        assert row["teacher_source"] == "off" and not row["auxiliary_block_stride"]
        _, counts = plan(sampler.batch(row), row, c, "baseline")
        assert set(counts) == {"ar"} and counts["ar"] > 0


def test_guard_partial_production(tmp_path):
    from types import SimpleNamespace

    from laland.train import preflight

    (tmp_path / "inventory.csv").write_text("config_name,usable_tokens\nen_cc,5\n")
    with pytest.raises(ValueError, match="Insufficient post-filter"):
        preflight(
            dict(recipe(), sanity=False), SimpleNamespace(manifest=dict(fixture=False)), tmp_path
        )


def test_end_to_end(tmp_path, corpus):
    args = Namespace(
        data=corpus.root,
        out=tmp_path / "original",
        size="tiny",
        variant="full",
        device="cpu",
        threads=1,
        verify_data=True,
        bf16=False,
        until=None,
        resume=None,
        cap=1048576,
    )
    train(args)

    def load(step):
        return torch.load(args.out / f"step-{step:05}.pt", weights_only=True)

    original = load(6)
    ref = load(1)["model"]
    for key, w in load(2)["model"].items():
        if key.startswith("backbone."):
            assert torch.equal(w, ref[key])
    assert all(torch.equal(ref["backbone." + k], v) for k, v in original["teacher"].items())
    assert set(json.loads((args.out / "train.jsonl").read_text().splitlines()[-1])["loss"]) == {
        "ar",
        "block_ce",
        "velocity",
        "router",
    }
    args.resume = args.out / "step-00002.pt"
    args.out = tmp_path / "restarted"
    train(args)
    resumed = load(6)
    assert resumed["sampler"] == original["sampler"]
    assert all(torch.equal(v, resumed["model"][k]) for k, v in original["model"].items())
    cases = tmp_path / "cases.jsonl"
    cases.write_text(
        '{"suite":"choice","prompt":"test","choices":["x","y"],"answer":0}\n{"suite":"answer","prompt":"test","answer":"a","max_tokens":4}'
    )
    report = tmp_path / "report.json"
    evaluate(
        Namespace(
            checkpoint=args.out / "step-00006.pt",
            data=corpus.root,
            out=report,
            seed=3,
            steps=4,
            cases=cases,
            split="test",
            limit=2,
            length=1024,
            threads=1,
            device="cpu",
            batch=[1, 8],
            keys=2,
            trials=2,
            reference=None,
            million_dry_run=False,
        )
    )
    result = json.loads(report.read_text())
    assert result["fixture"] and result["retrieval"]["finite"]
    assert set(result["benchmarks"]) == {"choice", "answer"}
    assert result["performance"][1]["batch"] == 8


def test_benchmark_formats():
    from laland.benchmarks import adapt, correct

    assert (
        adapt(
            {
                "suite": "ARC-Challenge",
                "question": "Q",
                "choices": {"label": ["A", "B"], "text": ["x", "y"]},
                "answerKey": "B",
            }
        )["answer"]
        == 1
    )
    assert (
        adapt(
            {
                "suite": "C-Eval",
                "question": "Q",
                "A": "a",
                "B": "b",
                "C": "c",
                "D": "d",
                "answer": "C",
            }
        )["answer"]
        == 2
    )
    assert correct(
        "Result 1234", adapt({"suite": "GSM8K", "question": "Q", "answer": "#### 1,234"})
    )
    assert correct(
        r"\boxed{\frac{2}{3}}",
        adapt({"suite": "MATH", "problem": "P", "solution": r"x = \boxed{\frac{2}{3}}"}),
    )
    case = adapt({"suite": "RULER", "input": "Q", "outputs": ["12", "456"]})
    assert correct("12, 456", case)
    assert not correct("123, 456", case)


def test_duplicate_and_split(tmp_path):
    import sqlite3

    from laland.data import stage

    db = sqlite3.connect(tmp_path / "test.sqlite")
    docs = [
        ("en_cc", "1", dict(text="Some example prose.")),
        ("zh_cc", "2", dict(text="  some EXAMPLE   prose.")),
        ("math_l4_megamath", "3", dict(problem="pi?", text="A")),
        ("math_l5_megamath", "4", dict(problem="pi?", text="B")),
        ("en_cc", "5", dict(text="Excluded answer")),
        ("qa_llama_nemotron_text", "6", dict(text="ambiguous")),
    ]
    stats = stage(db, docs, 0, ["excluded answer"], False)
    assert db.execute("SELECT count(*) FROM raw").fetchone()[0] == 2
    assert stats["qa_llama_nemotron_text.quarantined"] == 1


def test_sampler_restore_after_partial_records(corpus):
    c = recipe("tiny")
    small_run(c)
    jobs = list(allocate(c, 1048576))
    sampler = Sampler(corpus, c["training"])
    sampler.batch(jobs[0])
    snapshot = sampler.state()
    target = [sampler.batch(r) for r in jobs[1:]]
    restored = Sampler(corpus, c["training"], snapshot)
    assert [restored.batch(r) for r in jobs[1:]] == target


def test_mixed_source_masks(corpus):
    from laland.audit import mixed_smoke

    result = mixed_smoke(corpus, "tiny", torch.device("cpu"))
    assert result["grad_norm"] > 0 and len(result["sources"]) == 11
    for src, r in result["sources"].items():
        assert r["nll"] > 0 and 0 < r["labels"] < r["inputs"]
        if src.startswith("qa_"):
            assert r["labels"] < r["inputs"] - 1


def test_matched_retrieval_controls(corpus):
    from array import array

    from laland.evaluate import aligned_matches, matched_trial

    full, changed, removed, query, offsets, answer, alternate = matched_trial(
        corpus, "en_cc", "val", 1024, 2, 0, 0.5, random.Random(1)
    )
    assert len(full) == len(changed) == len(removed) == 1024
    assert full[-len(query) :] == changed[-len(query) :] == removed[-len(query) :] == query
    for i, pos in enumerate(offsets):
        a = answer[4 * i : 4 * i + 4]
        b = alternate[4 * i : 4 * i + 4]
        for ids, expected in [(full, ([pos], [])), (changed, ([], [pos])), (removed, ([], []))]:
            data = array("H", ids).tobytes()
            assert (aligned_matches(data, a), aligned_matches(data, b)) == expected
        assert full[pos - 8 : pos] == changed[pos - 8 : pos]


def test_preflight_qa_context_limits(tmp_path):
    from types import SimpleNamespace

    from laland.train import preflight

    c = dict(recipe(), sanity=False)
    quotas = c["training"]["data"]["quota_tokens"]
    profile = {
        f"{src}.train": dict(
            tokens=n, mass_above={str(k): 0 for k in (4096, 16384, 65536, 131072, 524288, 1048576)}
        )
        for src, n in quotas.items()
    }
    for src in ["en_cc", "zh_cc"]:
        for split in ("val", "test"):
            profile[f"{src}.{split}"] = dict(records=20)
    (tmp_path / "inventory.csv").write_text(
        "config_name,usable_tokens\n" + "".join(f"{src},{n}\n" for src, n in quotas.items())
    )
    corpus = SimpleNamespace(manifest=dict(fixture=False, profile=profile))
    preflight(c, corpus, tmp_path)
    src = "qa_llama_nemotron_text"
    profile[src + ".train"]["mass_above"]["4096"] = quotas[src]
    with pytest.raises(ValueError, match="Insufficient intact"):
        preflight(c, corpus, tmp_path)
