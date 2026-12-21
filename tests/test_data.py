import json

import pytest

from laland.data import MARK, REVISION, inputs, inspect_rows, spans
from laland.packing import anchor


def test_local_shards_and_schema(tmp_path):
    pq = pytest.importorskip("pyarrow.parquet")
    pa = pytest.importorskip("pyarrow")
    (tmp_path / "en_cc").mkdir()
    pq.write_table(pa.table({"text": ["one", "two"]}), tmp_path / "en_cc" / "a.parquet")
    (tmp_path / "zh_cc.jsonl").write_text(json.dumps({"text": "语言"}) + "\n")
    (tmp_path / "code_repo_list.jsonl").write_text('{"text":"excluded"}')
    stats = inspect_rows(inputs(tmp_path, REVISION, 1, 0, True))
    assert stats["en_cc"]["records"] == 1 and stats["zh_cc"]["han"] == 2
    assert "code_repo_list" not in stats


def test_text_qa_boundaries():
    row = {"text": "<|im_start|>user\nQ<|im_end|>\n<|im_start|>assistant\nA<|im_end|>"}
    pairs = list(spans("qa_llama_nemotron_text", row))
    assert [text for text, active in pairs if active] == ["A"]
    with pytest.raises(ValueError):
        list(spans("qa_llama_nemotron_text", dict(text=row["text"] + "ambiguous")))


def test_temporal_pair():
    def doc(value):
        tokens = [MARK["doc"], *range(13, 23), value, *range(30, 57), MARK["eos"]]
        return dict(
            ids=tokens, mask=[True] * len(tokens), src="en_cc", ref=str(value), family=str(value)
        )

    a, b = doc(100), doc(200)
    for x, y in ((a, b), (b, a)):
        head, tail = anchor(x, "update", y)
        offset = next(iter(tail.answers))
        assert head.ids[tail.answers[offset][0]] == tail.ids[offset] == x["ids"][11]


def test_plain_qa_boundaries():
    def parse(text):
        return list(spans("qa_nemotron_specialized", dict(text=text)))

    parts = parse("Question: Compute\n6 * 7.\nAnswer: 42")
    assert [s for s, m in parts if m] == ["42"]
    for bad in (
        "Question: no answer",
        "Question: q\nAnswer: a\nAnswer: b",
        "Question: q\nAnswer: ",
    ):
        with pytest.raises(ValueError):
            parse(bad)


def test_duplicate_distractors():
    from laland.packing import Sampler, unique_evidence

    class Filler:
        tok = None
        change = False

        def get(self, src, split, i):
            shared = range(1000, 1008) if not self.change or i != 1 else range(2000, 2008)
            ids = [0] + [12 + i] * 15 + list(shared) + [312 + i] * 7 + [1]
            return dict(
                src=src, ref=str(i), family=f"{i:064x}", ids=ids, mask=[False] + [True] * 31
            )

    f = Filler()
    sampler = Sampler(f, dict(schedule=[dict(id="C", quota_tokens={"en_cc": 16384}, updates=1)]))
    row = dict(stage="C", streams=1, linked_streams=1, context=16384, local_step=1)
    initial = sampler.state()
    with pytest.raises(ValueError, match="Repeated answer"):
        sampler.batch(row)
    assert sampler.state() == initial
    f.change = True
    (ex,) = sampler.batch(row)
    assert unique_evidence(ex) and len(ex.ids) == 16384
    assert ex.provenance[-1][3] == "1"
    assert sampler.used["C"]["en_cc"] == 16384 and sampler.linked["span"] == 16384


def test_llama_text_boundaries():
    src = "qa_llama_nemotron_text"
    row = dict(text="input: Question: 1+2?\n\noutput: 3\n")
    assert [s for s, m in spans(src, row) if m] == ["3"]
    with pytest.raises(ValueError):
        list(spans(src, dict(text="input: ambiguous\noutput: 1\noutput: 2")))


def test_defer_qa_across_context_changes():
    from laland.packing import Sampler

    class Docs:
        def get(self, src, split, i):
            if i > 2:
                return None
            return {"ids": [25] * [100, 20, 90][i], "ref": str(i)}

    src = "qa_llama_nemotron_text"
    sampler = Sampler(Docs(), dict(schedule=[]))
    sampler.context = 128
    assert [r["ref"] for r in sampler.refill(src)] == ["0", "1", "2"]
    sampler.context = 64
    assert sampler.refill(src).pop()["ref"] == "1"
    assert not sampler.refill(src)
    restored = Sampler(Docs(), dict(schedule=[]), sampler.state())
    restored.context = 128
    assert [r["ref"] for r in restored.refill(src)] == ["2", "0"]
