"""Synthetic and scalar oracles for conditional rank protection."""

import numpy as np
import pytest

from bridge_probe.conditional import ConditionalIndex, Signals, compare, decide
from bridge_probe.conditional_probe import competing
from bridge_probe.control import lexical
from bridge_probe.fixtures import cases
from bridge_probe.index import PrefixIndex


def grams(row, k):
    return {tuple(row[i : i + k]) for i in range(17 - k)}


def scalar(query, rows):
    q = grams(query, 3)
    l, r, a, b = (grams(page, 3) for page in rows)
    banned = grams(query, 2)
    link = {t for t in a & b if t[:2] not in banned and t[1:] not in banned}
    return Signals(len(q & l), len(q & l & r), len(q & a), len(link))


def test_only_exact_comparisons_and_permutation_invariance():
    rng = np.random.default_rng(12839)
    for vocab in (2, 5, 30, 250000):
        perm = rng.choice(262144, size=vocab, replace=False)
        for _ in range(10):
            words = rng.integers(vocab, size=(5, 16), dtype=np.int32)
            words[1, 1:6] = words[0, 4:9]
            words[3, 8:13] = words[4, :5]
            expected = scalar(words[0], words[1:])
            assert (
                compare(words[0], words[1:]) == expected == compare(perm[words[0]], perm[words[1:]])
            )
    # Original query trigrams never double count as residual support.
    row = np.arange(16, dtype=np.int32)
    assert compare(row, np.tile(row, (4, 1))) == Signals(14, 14, 14, 0)


def test_decision_never_changes_primary_rank_or_mixes_an_unobserved_pair():
    direct = (9, 10)
    for first in range(4):
        for common in range(first + 1):
            for chain in range(4):
                bits = Signals(first, common, chain, chain)
                for bridge in ((9, 10), (10, 9), (9, 20), (20, 9), (20, 30)):
                    strict, flex = decide(direct, bridge, bits)
                    assert strict[0] == direct[0]
                    assert set(strict) in (set(direct), set(bridge))
                    assert set(flex) in (set(direct), set(bridge))
                    if chain <= common:
                        assert strict == flex == direct
                    if direct[0] not in bridge:
                        assert strict == direct
                        assert flex == (bridge if chain > first else direct)
    assert decide((3, 2), (3, 9), Signals(3, 0, 9, 1)) == ((3, 9), (3, 9))
    assert decide((1, 2), (3, 4), Signals(0, 0, 2, 1)) == ((1, 2), (3, 4))


def test_compact_lexical_parity_and_shared_incremental_prefix():
    rng = np.random.default_rng(4888)
    for vocab in (8, 72, 248070):
        x = rng.integers(vocab, size=16384 * 2, dtype=np.int32)
        x[300:900] = 2
        idx = ConditionalIndex()
        start = 0
        for end in (16, 32, 64, 224, 640, 1024, 14432, 16384, 32768):
            idx.extend(x[start:end])
            route = idx.compare_routes()
            assert route.lexical == lexical(x[:end])
            assert (
                route.bridge
                == PrefixIndex(bucket_bits=20).extend(x[:end]).select(policy="guarded").selected
            )
            assert (
                route.posting_slots <= 124 and route.count_reads <= 30 and route.staged_pages <= 128
            )
            start = end
        assert route == ConditionalIndex().extend(x).compare_routes()
        # A caller's future edits cannot mutate a saved prefix archive.
        x[:] = 0
        assert route == idx.compare_routes()
    with pytest.raises(ValueError):
        ConditionalIndex().compare_routes()


def test_generated_cases_control_and_storage_bound():
    for entries in (cases(32102), competing(32102)):
        for r in entries:
            idx = ConditionalIndex().extend(r.prefix)
            answer = idx.compare_routes()
            assert answer.lexical == lexical(r.prefix)
            assert answer.protected[0] == answer.lexical[0]
            assert idx.storage["lexical_bytes"] == 2 * (1 << 20)
            assert sum(n for k, n in idx.storage.items() if k != "used_raw_bytes") == 10 * (1 << 20)
    repeated = np.full(524288, 248069, dtype=np.int32)
    idx = ConditionalIndex().extend(repeated)
    assert idx.compare_routes().lexical == (32766, 32765)
    assert int(idx.terms.max()) == 32767


def test_control_counts_match_the_frozen_packet_replay(monkeypatch):
    import tempfile
    from pathlib import Path
    from bridge_probe import training
    from bridge_probe import conditional_training as cli
    from bridge_probe.tests.test_training import packets

    with tempfile.TemporaryDirectory() as folder:
        root = packets(Path(folder), monkeypatch)
        baseline = training.replay(root)
        dual = cli.replay(root)
        again = cli.replay(root)
        assert dual == again
        assert dual["design"]["gate_ngram_equalities"] == 1401
        for cut in ("first_query", "all_queries"):
            for task in training._TASKS:
                original = baseline["pooled"][cut][task]
                new = dual["pooled"][cut][task]
                for key, value in original.items():
                    if key.startswith(("lexical_", "bridge_")) and not key.endswith("_only"):
                        assert new[key] == value
                assert new["protected_new_first"] == 0
                assert new["protected_all_required_top2"] <= new["either_preserving_first"]
                assert (
                    new["protected_all_required_top2"]
                    == new["lexical_all_required_top2"]
                    + new["protected_gain"]
                    - new["protected_loss"]
                )
                if task == "update":
                    assert new["protected_stale_first"] == new["lexical_stale_first"]
        bad = root / "evaluation"
        bad.mkdir()
        with pytest.raises(ValueError):
            cli.replay(bad)
        x = root / "part-04609" / "release.json"
        x.write_bytes(b"{}")
        with pytest.raises(ValueError):
            cli.replay(root)


def test_late_link_change_cannot_change_first_query():
    from bridge_probe.conditional_training import _packet
    from bridge_probe.tests.test_training import generated

    tokens, row = generated("related", 4900)
    initial = _packet([row], tokens[None], None)
    tokens[row["answers"][0][0] :] = 1000
    changed = _packet([row], tokens[None], None)
    assert initial["first_query"] == changed["first_query"]
    assert initial["all_queries"] != changed["all_queries"]
