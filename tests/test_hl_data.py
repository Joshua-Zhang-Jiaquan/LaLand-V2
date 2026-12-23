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
    token = raw.parent / "tokens.u32"
    token.write_bytes(token.read_bytes()[:-4])
    with pytest.raises(ValueError):
        Corpus(tmp_path / "a")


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
