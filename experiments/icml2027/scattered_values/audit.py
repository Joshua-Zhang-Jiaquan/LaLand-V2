"""Recover edits and page ownership from visible tokens, independently of the sampler."""

from hashlib import sha256

from equality_probe import binding, design
from pair_access import need
from pair_access.lookup import direct
from pair_probability.layout import variants

from . import VIEWS, _random, panel, train


def _diff(a, b):
    return {i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y}


def _pages(q, width, maximum):
    need(type(q) is design.Quartet and len(q.rows) == 4 and type(q.noise) is int
         and 0 <= q.noise < 2**32 and all(type(j) is int for j in q.order)
         and sorted(q.order) == list(range(4)), "quartet order")
    found = []
    for j in q.order:
        row = q.rows[j]
        need(type(row) is bytes and len(row) == width+32 and row[width:] == bytes(32)
             and max(row) <= maximum and row[-48:-32] == q.rows[0][-48:-32], "visible IDs")
        prefix, query = row[:-32], row[-48:-32]
        names = [query[:8], query[8:]]
        addresses = tuple(p for key in names for p in range(width//16-1)
                          if prefix[16*p:16*p+8] == key)
        need(len(set(query)) == 16 and len(addresses) == len(set(addresses)) == 2
             and names == [prefix[16*p:16*p+8] for p in addresses], "key lookup")
        # The later half of the query has the larger lexical weights.
        need(direct(prefix) == addresses[::-1], "prefix lexical oracle")
        found.append(addresses)
    need(len(set(found)) == 1, "edits affect retrieval")
    return found[0]


def _edits(q, pages, value):
    # Infer each value location from counterfactual single-bit changes.
    a, b, c, d = q.rows
    left, right = _diff(a, c), _diff(a, b)
    half = len(pages)//2
    need(len(left) == len(right) == half and left.isdisjoint(right)
         and left == _diff(b, d) and right == _diff(c, d)
         and _diff(a, d) == _diff(b, c) == left | right, "off-target edit")
    positions = {j//16: j for j in left | right}
    need(set(positions) == set(pages) and all(j%16 >= 8 for j in positions.values())
         and {j//16 for j in left} == set(pages[:half]), "wrong source page")
    ordered = sorted(positions.values())+[len(a)-32]
    need(all(y-x > 256 for x, y in zip(ordered, ordered[1:])), "local shortcut")
    for j, row in enumerate(q.rows):
        x, y = j//2, j%2
        bits = (x, y) if half == 1 else (x, 1-x, y, 1-y)
        need(tuple(row[positions[p]]-value for p in pages) == bits, "canonical bit order")
    return positions


def training(i, q):
    prior = design.quartet(True, i, 640)
    need(set(_pages(q, 640, 81)) == set(design.PAGES)
         and (q.noise, q.order) == (prior.noise, prior.order), "training metadata")
    pos = _edits(q, design.PAGES, 80)
    for row, original in zip(q.rows, prior.rows, strict=True):
        undo = bytearray(row)
        for p, j in pos.items():
            k = 16*p+15
            undo[k], undo[j] = undo[j], undo[k]
        need(undo == original, "training background changed")


def layout(views):
    """Check question binding, immutable archives and changes relative to fresh."""
    need(tuple(views) == VIEWS and all(len(v) == 4 for v in views.values()), "view set")
    fresh = views["fresh"]
    reference = fresh[0].q
    for name, questions in views.items():
        first = questions[0].q
        value = 82 if name == "unseen" else 80
        edges = []
        for k, t in enumerate(questions):
            q = t.q
            edges.append(_pages(q, 1280, value+1))
            need(type(t) is binding.Question and tuple(sorted(edges[-1])) == t.pages
                 and all(type(v) is int for v in (*t.pages, *t.row_index))
                 and t.row_index == tuple(j ^ k for j in range(4))
                 and (q.order, q.noise) == (reference.order, reference.noise)
                 and q.rows[0][-48:] == fresh[k].q.rows[0][-48:]
                 and all(q.rows[r][:-48] == first.rows[j][:-48] for j, r in enumerate(t.row_index)),
                 "mismatched archive, question or order")
        pages = (edges[0][0], edges[3][0], edges[0][1], edges[3][1])
        need(len(set(pages)) == 4 and edges == [(x, y) for x in pages[:2] for y in pages[2:]]
             and set(pages) != set(binding.ADDRESSES)
             and all(p-a in (0, 1) for p, a in zip(sorted(pages), binding.ADDRESSES, strict=True)),
             "question pairing")
        pos = _edits(first, pages, value)
        slots = {j%16 for j in pos.values()}
        if name == "split":
            need(slots == {8, 10, 12, 14}, "split offset")
        elif name == "common":
            need(len(slots) == 1 and 15 not in slots, "common offset")
        else:
            need(slots == {15}, "fixed offset")
        for (x, y), t in zip(edges, questions, strict=True):
            for j, row in enumerate(t.q.rows):
                need((row[pos[x]], row[pos[y]]) == (value+j//2, value+j%2), "queried bits")
        for row, original in zip(first.rows, reference.rows, strict=True):
            undo = bytearray(row)
            for p, j in pos.items():
                start = 16*p
                end = start+15
                if name == "unseen":
                    undo[end] -= 2
                elif name == "distractors":
                    changes = [k for k in range(start+8, end) if undo[k] != original[k]]
                    need(sorted(undo[k] for k in changes) == [80, 81], "wrong distractors")
                    for k in changes:
                        undo[k] = original[k]
                else:
                    undo[end], undo[j] = undo[j], undo[end]
            need(undo == original and row.count(value) == row.count(value+1)
                 == (6 if name == "distractors" else 2), "unregistered change")


def _old_keys():
    # The previous kernel transfer used this exact public key-generation prefix.
    for i in range(12):
        rng = _random("pair-kernel-v1", i)
        rng.randrange(1, 16)
        rng.shuffle(list(range(4)))
        raw = bytes(rng.sample(range(48, 80), 32))
        yield from (raw[j:j+8] for j in range(0, 32, 8))
        for questions in (binding.panel(i), variants(i)["fresh"]):
            for t in questions:
                yield t.q.rows[0][-48:-40]
                yield t.q.rows[0][-40:-32]
    for i in range(24):
        q = design.quartet(False, i, 640)
        yield q.rows[0][-48:-40]
        yield q.rows[0][-40:-32]


def commitment():
    need(design.LABELS == (91, 90, 90, 91) and design.PAGES == (0, 18), "reference setup")
    digest = sha256(b"scattered-values-v1")
    names, histories, noise = set(_old_keys()), set(), set()

    def register(q, keys):
        # First 624 visible IDs suffice to compare histories of unequal lengths.
        background = {sha256(r[:624]).digest() for r in q.rows}
        need(noise.isdisjoint((q.noise,)) and histories.isdisjoint(background)
             and names.isdisjoint(keys), "reused identity")
        noise.add(q.noise)
        histories.update(background)
        names.update(keys)

    for i in range(192):
        q = train(i)
        training(i, q)
        register(q, {q.rows[0][-48:-40], q.rows[0][-40:-32]})
        digest.update(bytes.fromhex(q.digest()))
    for i in range(12):
        views = {v: panel(i, v) for v in VIEWS}
        layout(views)
        fresh = views["fresh"]
        keys = {t.q.rows[0][j:j+8] for t in fresh for j in (-48, -40)}
        need(len(keys) == 4 and len(set(b"".join(keys))) == 32, "name reuse within layout")
        register(fresh[0].q, keys)
        for name, questions in views.items():
            digest.update(name.encode())
            for t in questions:
                digest.update(bytes.fromhex(t.q.digest()) + bytes(t.pages) + bytes(t.row_index))
    return digest.hexdigest()
