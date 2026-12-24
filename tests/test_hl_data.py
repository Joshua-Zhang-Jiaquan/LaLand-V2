import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from laland.hl_data import Corpus, describe, fixture, pack


def test_wide_and_replay(tmp_path):
    raw = fixture(tmp_path / "nex", True)
    a = pack(raw, tmp_path / "a", 32)
    b = pack(raw, tmp_path / "b", 32)
    assert a["splits"] == b["splits"]
    c = Corpus(tmp_path / "a")
    parts = [p for i in range(c.windows("train")) for p in c.window(i)]
    assert all(
        p["ids"][:2].tolist() == [65536, 248319]
        for p in parts
        if not p["offset"] and len(p["ids"]) >= 2
    )
    assert not any(p["active"][0] for p in parts)
    assert sum(int(p["active"].sum()) for p in parts) == a["splits"]["train"]["targets"]
    assert len(a["splits"]["train"]["sources"]) == 11
    proof = a["splits"]["train"]
    assert proof["batches"] == c.windows("train") // 2 > 0
    for batch, targets in c.db.execute("SELECT batch, targets FROM batches"):
        assert targets == sum(
            int(p["active"].sum()) for i in (2 * batch, 2 * batch + 1) for p in c.window(i)
        )
    proof["batch_digest"] = "altered"
    (tmp_path / "a" / "manifest.json").write_text(json.dumps(a))
    with pytest.raises(ValueError, match="batch proof"):
        Corpus(tmp_path / "a")
    token = raw.parent / "tokens.u32"
    token.write_bytes(token.read_bytes()[:-4])
    with pytest.raises(ValueError):
        Corpus(tmp_path / "b")


@pytest.mark.parametrize(
    "error",
    ["overlap", "range", "duplicate", "narrow", "signed", "special", "bad_id", "masked", "vocab"],
)
def test_reject_invalid(tmp_path, error):
    raw = fixture(tmp_path / "nex", True)
    m = json.loads(raw.read_text())
    index = raw.parent / "index.parquet"
    rows = pq.read_table(index).to_pylist()
    if error == "overlap":
        rows[1]["offset"] -= 1
    if error == "range":
        rows[0]["length"] = 2**60
    if error == "duplicate":
        rows[-1]["group"] = rows[0]["group"]
    if error == "masked":
        rows[0]["masked"] = [[2, 1000]]
    if error == "narrow":
        m["dtype"] = "<u2"
    if error == "signed":
        m["dtype"] = "<i4"
    if error == "vocab":
        m["vocab"] = 248448
    if error == "special":
        m["special_tokens"] = "insert_eos"
    if error == "bad_id":
        p = raw.parent / "tokens.u32"
        x = np.fromfile(p, dtype="<u4")
        x[0] = 248320
        x.tofile(p)
        m["shards"][0].update(describe(p))
    pq.write_table(pa.Table.from_pylist(rows), index)
    m["index"] = describe(index)
    raw.write_text(json.dumps(m))
    with pytest.raises(ValueError):
        pack(raw, tmp_path / "bad", 32)
    assert not (tmp_path / "bad").exists()


def test_padded_tokenizer_and_text_inventory(tmp_path):
    """Exercise the production reader offline with a fixed vocabulary. No fitting."""
    from tokenizers import Tokenizer, models

    from laland.hl_data import inputs

    raw = fixture(tmp_path / "raw", wide=True)
    m = json.loads(raw.read_text())
    texts = {"english": "hello", "chinese": "你好", "math": "2+2", "code": "x=1"}
    vocabulary = {s: i for i, s in enumerate(texts.values())}
    vocabulary.update({f"t{i}": i for i in range(len(texts), 248066)})
    tok = Tokenizer(models.WordLevel(vocabulary))
    path = raw.parent / "tokenizer.json"
    tok.save(str(path))
    probes = {k: dict(text=v, ids=[vocabulary[v]]) for k, v in texts.items()}
    m.update(
        fixture=False,
        revision="offline-test",
        tokenizer=dict(family="qwen3.5", revision="fixed-test", probes=probes, **describe(path)),
    )
    raw.write_text(json.dumps(m))
    _, _, loaded = inputs(raw)
    assert loaded.id_to_token(248319) is None
    assert loaded.id_to_token(65536) == "t65536"
    # The fixture deliberately put a reserved ID in a document.
    with pytest.raises(ValueError, match="outside tokenizer"):
        pack(raw, tmp_path / "reserved")
    file = raw.parent / "tokens.u32"
    ids = np.fromfile(file, dtype="<u4")
    ids[ids == 248319] = 248065
    ids.tofile(file)
    m["shards"][0].update(describe(file))
    raw.write_text(json.dumps(m))
    report = pack(raw, tmp_path / "packed")
    assert report["vocab"] == 248320
    assert report["text_vocab"] == Corpus(tmp_path / "packed").text_vocab == 248066
    probes["math"]["ids"] = [1]
    raw.write_text(json.dumps(m))
    with pytest.raises(ValueError, match="probe mismatch"):
        inputs(raw)
