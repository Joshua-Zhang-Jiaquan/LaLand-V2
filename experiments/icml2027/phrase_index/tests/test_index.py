"""Synthetic pages and a scalar direct-index oracle. No external inputs."""

from collections import defaultdict

import numpy as np
import pytest

from bridge_probe.conditional import ConditionalIndex, compare, decide
from phrase_index.index import PhraseIndex, choices


def pairs(row, bits=18):
    return [(a * 1_000_003 ^ b * 104_729) % (1 << bits) for a, b in zip(row, row[1:])]


def keys(row, phrase):
    out = [(1, x) for x in row] + [(2, x) for x in pairs(row)]
    if phrase:
        for j in range(9):
            code = 0
            for x in row[j : j + 8]:
                code = (code * 1_000_003 + x) % (1 << 18)
            out.append((8, code))
    return out


def scalar(raw, phrase, bonus):
    pages = [tuple(row) for row in raw.tolist()]
    query = pages.pop()
    history = defaultdict(list)
    events = 0
    for i, page in enumerate(pages):
        events += len(set(pairs(page, 20)))
        for key in set(keys(page, phrase)):
            history[key].append(i)
    slots = []
    for key in keys(query, phrase):
        depth = 2 if not phrase or key[0] == 2 else 1
        slots.extend((history[key][::-1] + [-1] * depth)[:depth])
    ids = tuple(sorted(set(slots) - {-1}))
    scores = []
    for i in ids:
        score = 0
        for width in (1, 2):
            weights = {query[j : j + width]: width * (15 + j + width) for j in range(17 - width)}
            found = {pages[i][j : j + width] for j in range(17 - width)}
            score += sum(value for gram, value in weights.items() if gram in found)
        whole = any(pages[i][u : u + 8] == query[v : v + 8] for u in range(9) for v in range(9))
        if score:
            scores.append((bonus and whole, score, i))
    selected = [i for _, _, i in sorted(scores, reverse=True)[:2]]
    for i in reversed(range(len(pages))):
        if len(selected) == 2:
            break
        if i not in selected:
            selected.append(i)
    return tuple(slots), ids, tuple(selected), sum(map(len, history.values())), events


@pytest.mark.parametrize("n,vocab", [(3, 17), (42, 6), (57, 248070)])
def test_exact_postings_direct_ranking_protection_and_cost(n, vocab):
    raw = np.random.default_rng(808).integers(vocab, size=(n, 16), dtype=np.int32)
    raw[-1, :4] = raw[0, -4:]
    prefix = raw.ravel()
    prefix.flags.writeable = False
    out = choices(prefix)
    assert tuple(out) == ("P0R0", "P0R1", "P1R0", "P1R1")
    assert out == choices(prefix, split=True)
    index = ConditionalIndex().extend(prefix)
    control = index.compare_routes()
    bridge = index.select(policy="guarded")
    for method, actual in out.items():
        slots, ids, selected, events, bridge_events = scalar(
            raw, method[1] == "1", method[3] == "1"
        )
        assert (actual.postings, actual.candidates, actual.lexical) == (slots, ids, selected)
        assert actual.bridge == bridge.selected
        signals = compare(raw[-1], raw[list(selected + bridge.selected)])
        assert actual.protected == decide(selected, bridge.selected, signals)[0]
        assert actual.work == dict(
            lexical_bytes=2 << 20,
            bridge_bytes=6 << 20,
            allocated_raw_bytes=2 << 20,
            used_raw_bytes=prefix.nbytes,
            posting_slots=len(slots) + bridge.posting_ids,
            count_reads=bridge.frequency_reads,
            staged_pages=len(ids) + bridge.raw_candidate_pages + 4,
            lexical_updates=events,
            bridge_updates=bridge_events,
            verification_pairs=81 * len(ids) if method[-1] == "1" else 0,
        )
        assert all(type(x) is int for x in actual.work.values())
        assert all(type(x) is int for values in actual[:5] for x in values)
    assert out["P0R0"].lexical == control.lexical
    assert out["P0R0"].protected == control.protected
    for k in ("posting_slots", "count_reads", "staged_pages"):
        assert out["P0R0"].work[k] == getattr(control, k)


def test_standalone_append_holds_out_the_latest_page_across_a_tile():
    x = np.random.default_rng(98).integers(78, size=1040 * 16, dtype=np.int32)
    index = PhraseIndex()
    index.extend(x[:32])
    with pytest.raises(ValueError):
        index.query()
    start = 2
    for end in (3, 7, 1034, 1040):
        index.extend(x[start * 16 : end * 16])
        observed = index.query()
        offline = choices(x[: end * 16], split=True)
        assert observed == {k: offline[k] for k in ("P1R0", "P1R1")}
        assert index.storage["lexical_bytes"] == 2 << 20
        assert index.storage["used_raw_bytes"] == end * 64
        assert observed["P1R0"].work["bridge_updates"] == int(index.frequency.sum())
        start = end
    x.fill(0)
    assert index.query() == observed


def test_repeated_terms_and_distinct_updates():
    out = choices(np.full(5 * 16, 11, dtype=np.int32), split=True)
    assert out["P0R0"].postings == (3, 2) * 31
    assert out["P1R0"].postings == (3,) * 16 + (3, 2) * 15 + (3,) * 9
    for method, cell in out.items():
        assert cell.candidates == (2, 3) and cell.lexical == (3, 2)
        assert cell.work["lexical_updates"] == (8 if method[1] == "0" else 12)
        assert cell.work["bridge_updates"] == 4


def test_split_effects_of_crowding_and_exact_priority():
    pages = np.zeros((6, 16), dtype=np.int32)
    key = np.arange(1, 9)
    pages[0, :8] = key
    pages[[1, 3], :7] = key[:-1]
    pages[[2, 4], :7] = key[1:]
    pages[-1, :8] = 1
    pages[-1, 8:] = key
    out = choices(pages.ravel())
    assert 0 not in out["P0R1"].candidates
    assert 0 in out["P1R0"].candidates and out["P1R1"].lexical[0] == 0
    # Two equally strong but incomplete matches win on recency under R0.
    pages = np.full((4, 16), 99, dtype=np.int32)
    pages[3] = np.arange(16)
    pages[0, :8] = pages[3, :8]
    pages[1:3, :7] = pages[3, 9:]
    out = choices(pages.ravel())
    for layout in ("P0", "P1"):
        assert out[layout + "R0"].lexical == (2, 1)
        assert out[layout + "R1"].lexical == (0, 2)


def test_collisions_nominate_but_do_not_certify_content():
    # The page has no raw zero token. Its first bigram hashes to the zero bucket.
    pages = np.repeat(np.arange(5, dtype=np.int32)[:, None], 16, axis=1)
    pages[-1] = 0
    pages[0] = [104729, 1000003 % (1 << 18)] * 8
    for cell in choices(pages.ravel()).values():
        assert 0 in cell.candidates and cell.lexical == (3, 2)
    # Change two IDs so the polynomial at the last query start is unchanged.
    pages = np.full((3, 16), 99, dtype=np.int32)
    pages[2] = np.arange(1, 17)
    pages[0, :8] = pages[2, :8]
    pages[1, :8] = pages[2, 8:]
    pages[1, 0] += 1
    pages[1, 1] = (10 - 1_000_003) % (1 << 18)
    pages[1, 8:15] = pages[2, :7]
    out = choices(pages.ravel())
    assert out["P1R1"].postings[-1] == 1
    assert out["P1R0"].lexical == (1, 0)
    assert out["P1R1"].lexical == (0, 1)


def test_empty_postings_and_input_validation():
    x = np.zeros(48, dtype=np.int32)
    x[32:] = 1
    for cell in choices(x).values():
        assert not cell.candidates and cell.lexical == (1, 0)
    for bad in (x[:32], x[:-1], x.reshape(3, 16), x.astype("int64"), x - 1, x + (1 << 18)):
        with pytest.raises(ValueError):
            choices(bad)
    with pytest.raises(ValueError):
        choices(x, split=1)
