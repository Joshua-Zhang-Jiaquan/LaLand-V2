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
