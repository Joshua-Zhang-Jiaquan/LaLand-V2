import json
import random
from argparse import Namespace

import pytest
import torch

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


def test_gates():
    r = dict(
        step=45000,
        manifest="corpus",
        variant="full",
        reference_step=42000,
        split="val",
        reference_nll=dict(en_cc=2, zh_cc=3),
        nll=dict(en_cc=2.04, zh_cc=3),
        retrieval=dict(
            length=131072,
            eligible=20,
            keys=1,
            finite=True,
            page_recall=0.7,
            exact=0.5,
            removed_exact=0.4,
        ),
    )
    assert gate(r, 131072, 45000, "corpus", "full")
    r["nll"]["zh_cc"] = 3.061
    assert not gate(r, 131072, 45000, "corpus", "full")
    assert not gate({}, 524288, 45500, "corpus", "full")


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
