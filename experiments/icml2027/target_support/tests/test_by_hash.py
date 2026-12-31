import hashlib
import json

import numpy as np
import pytest

from target_support import by_hash as reader


def test_content_identity_and_dupes():
    docs, rows = {}, []
    for domain in reader.summary.DOMAINS:
        for i in range(59):
            a = np.full(16384, len(rows), dtype="<u4")
            source = hashlib.sha256(a).hexdigest()
            suffix = hashlib.sha256(a[-256:]).hexdigest()
            docs[domain, source] = a
            rows.append(
                dict(
                    domain=domain,
                    id=i,
                    source=source,
                    suffix=suffix,
                    tokens=256,
                    span=16384,
                )
            )
    values = reader.match_documents(docs, rows)
    assert len(values) == 236 and values[-1][2] == 235
    with pytest.raises(ValueError):
        reader.match_documents(docs, rows[:-1])
    with pytest.raises(ValueError):
        reader.match_documents(docs, list(reversed(rows)))
    with pytest.raises(ValueError):
        reader.match_documents(docs, [rows[0], dict(rows[0], id=1), *rows[2:]])
    docs[rows[0]["domain"], rows[0]["source"]][12] = 99
    with pytest.raises(ValueError):
        reader.match_documents(docs, rows)


def test_verified_reader_rejects_changed_inputs(tmp_path):
    f = tmp_path / "a.json"
    raw = b'{"a":2}'
    f.write_bytes(raw)
    identity = hashlib.sha256(raw).hexdigest()
    assert reader.read(f, identity) == json.loads(raw)
    f.write_bytes(raw + b"\n")
    with pytest.raises(ValueError):
        reader.read(f, identity)
    with pytest.raises(ValueError):
        reader.receipt(tmp_path, {})
