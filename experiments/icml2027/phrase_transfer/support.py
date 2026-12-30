"""Post-decision natural-text support. No index, gate or model calls.

Eligibility requires one intact key plus continuation on the same historical
page. The pointer may instead assemble proposals from separate retained IDs.
All changes compare ordered page pairs to the corresponding P0R0 pair.
"""

from struct import pack

import numpy as np

from phrase_index.reader import ARMS, Read, need

VOCAB = 248070
PAGE = 16
LOCAL_START = 768


def _evidence(history, key, gold):
    """Filter by first ID before gathering the eight-ID key and any in-page continuation."""
    row, start = np.nonzero(history[:, :9] == key[0])
    hit = (history[row[:, None], start[:, None] + np.arange(8)] == key).all(1)
    room = hit & (start <= 4)
    pages = row[room]
    tails = history[pages[:, None], start[room, None] + np.arange(8, 12)]
    good = (tails == gold).all(1)
    eligible = set(pages[good].tolist())
    return bool(hit.any()), bool(room.any()), eligible, bool(eligible) and not good.all()


def _independent(prefix, gold):
    """Locate exact little-endian byte strings, rejecting unaligned and cross-page hits."""
    raw = prefix[:-16].tobytes()
    pattern = pack("<12i", *prefix[-8:].tolist(), *gold)
    pages = set()
    cursor = 0
    while (pos := raw.find(pattern, cursor)) >= 0:
        page, byte = divmod(pos, 64)
        if byte <= 16 and byte % 4 == 0:
            pages.add(page)
        elif byte < 16:
            # An unaligned hit can overlap a later aligned occurrence on this page.
            cursor = pos + 1
            continue
        # A verified page need only be counted once. Starts after byte 16 cannot fit.
        cursor = (page + 1) * 64
    return pages


def _banks(read, count):
    need(
        type(read) is Read
        and type(read.use) is type(read.accept) is bool
        and type(read.ids) is tuple
        and len(read.ids) == 4
        and all(type(x) is int and -1 <= x < VOCAB for x in read.ids)
        and (not read.accept or -1 not in read.ids),
        "invalid or incomplete accepted proposal",
    )
    lexical = getattr(read.route, "lexical", None)
    protected = getattr(read.route, "protected", None)
    for pair in (lexical, protected):
        need(
            type(pair) is tuple
            and len(pair) == 2
            and all(type(i) is int and 0 <= i < count for i in pair)
            and pair[0] != pair[1],
            "invalid historical pair",
        )
    need(lexical[0] == protected[0], "changed first page")
    return lexical, protected, protected[: 1 + read.use], protected if read.accept else lexical


def evaluate(prefix, gold, predictions):
    """Score four previously frozen reads. The final page is visible but never a candidate."""
    need(
        isinstance(prefix, np.ndarray)
        and not np.ma.isMaskedArray(prefix)
        and prefix.ndim == 1
        and prefix.dtype == np.dtype("<i4")
        and not prefix.flags.writeable
        and 3 * PAGE <= prefix.size <= 16384 - 32
        and prefix.size % PAGE == 0
        and 0 <= prefix.min() <= prefix.max() < VOCAB,
        "invalid clean prefix",
    )
    need(
        type(gold) is tuple
        and len(gold) == 4
        and all(type(x) is int and 0 <= x < VOCAB for x in gold),
        "invalid continuation",
    )
    need(isinstance(predictions, dict) and tuple(predictions) == ARMS, "wrong arm order")
    pages = prefix.reshape(-1, PAGE)
    history = pages[:-1]
    banks = {arm: _banks(predictions[arm], len(history)) for arm in ARMS}
    # Keep the support check local to the handful of pages that can supply proposals.
    selected = {i for lexical, protected, _, _ in banks.values() for i in lexical + protected}
    raw = {i: tuple(history[i].tolist()) for i in selected}
    for arm, (_, _, retained, _) in banks.items():
        need(
            all(x == -1 or any(x in raw[i] for i in retained) for x in predictions[arm].ids),
            "proposal outside retained support",
        )

    key, room, eligible, ambiguous = _evidence(history, pages[-1, 8:], gold)
    need(eligible == _independent(prefix, gold), "eligibility scans disagree")
    far = prefix.size > 4096 and any(i < LOCAL_START for i in eligible)
    first = {i for i, page in raw.items() if gold[0] in page}
    four = {i for i in first if any(raw[i][j : j + 4] == gold for j in range(13))}
    baseline, baseline_protected, _, baseline_joint = banks["P0R0"]
    results = {}
    for arm, (lexical, protected, retained, joint) in banks.items():
        pred = predictions[arm]
        full, exact = -1 not in pred.ids, pred.ids == gold
        values = dict(
            key=key,
            room=room,
            eligible=bool(eligible),
            far=far,
            ambiguous=ambiguous,
            lexical=not eligible.isdisjoint(lexical),
            protected=not eligible.isdisjoint(protected),
            support=not eligible.isdisjoint(retained),
            joint=not eligible.isdisjoint(joint),
            first=not first.isdisjoint(lexical),
            four=not four.isdisjoint(lexical),
            full=full,
            exact=exact,
            accepted=pred.accept,
            accepted_exact=pred.accept and exact,
            wrong_full=full and not exact,
            wrong_ambiguous=full and not exact and ambiguous,
            changed=lexical != baseline,
            changed_joint=joint != baseline_joint,
            changed_protected=protected != baseline_protected,
        )
        results[arm] = {k: int(v) for k, v in values.items()}
    return results
