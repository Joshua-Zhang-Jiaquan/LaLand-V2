"""Exercise implementation and independent audit together with synthetic public IDs."""

import numpy as np
import pytest

from phrase_index import index, oracle, reader


@pytest.mark.parametrize("vocabulary", [2, 7, 29, 65537, 248070])
def test_postings_ordinality_and_update_counts(vocabulary):
    rng = np.random.default_rng(200 + vocabulary)
    for n in (3, 8, 31, 67):
        pages = rng.integers(vocabulary, size=(n, 16), dtype=np.int32)
        pages[-1, :8] = pages[0, 3:11]
        pages[-1, 11:] = pages[1, -5:]
        flat = pages.ravel()
        matches = index.choices(flat, split=True)
        oracle.check(flat, matches)
        assert matches == index.choices(flat, split=False)
        p = index.PhraseIndex()
        for piece in np.array_split(pages, 3):
            p.extend(piece.ravel())
        assert p.query() == {k: matches[k] for k in reader.ARMS[2:]}
        u = b = h = g = 0
        for x in pages[:-1].tolist():
            u += len(set(x))
            wide = [(a * 1000003) ^ (b * 104729) for a, b in zip(x, x[1:])]
            b += len({w % 2**18 for w in wide})
            g += len({w % 2**20 for w in wide})
            hashes = []
            for j in range(9):
                z = 0
                for v in x[j : j + 8]:
                    z = 1000003 * z + v
                hashes.append(z % 2**18)
            h += len(set(hashes))
        for k, r in matches.items():
            reader.validate(flat, r)
            assert r.work["lexical_updates"] == u + b + (h if k[1] == "1" else 0)
            assert r.work["bridge_updates"] == g


def test_predict_boundary():
    original = np.arange(4064, dtype="<i4")
    with pytest.raises(ValueError, match="prefix"):
        reader.nominate(original, False)
    sealed = np.frombuffer(original.tobytes(), dtype="<i4")
    records = reader.nominate(sealed, True)
    assert all(v.lexical == (252, 251) for v in records.values())
    assert all(not v.candidates for v in records.values())
    assert all(v.work["verification_pairs"] == 0 for v in records.values())
