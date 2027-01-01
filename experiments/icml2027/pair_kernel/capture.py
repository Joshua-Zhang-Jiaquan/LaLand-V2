"""Direct lexical selection and matched page audits on generated visible prefixes."""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256

from pair_access import need, read
from pair_access.lookup import direct
from pair_probability.layout import VARIANTS

from . import audit, counts, displacement


def lookup(prefix):
    addr = direct(prefix)
    valid = tuple(p >= 0 for p in addr for _ in range(16))
    return addr, read(prefix, addr, valid, enabled=True)


@dataclass
class Panel:
    groups: list
    addresses: list
    metadata: dict

    def pages(self):
        return [pair for group in self.groups for question in group for pair in question]


def capture(items, *, four):
    digest = sha256()
    groups, addresses = [], []
    hits = 0
    for layout in items:
        need(len(layout) == (4 if four else 1), "layout size")
        group = []
        for k, (q, expected) in enumerate(layout):
            need(len(q.rows) == 4 and sorted(q.order) == list(range(4))
                 and len({row[-48:-32] for row in q.rows}) == 1
                 and all(row[:-48] == layout[0][0].rows[i ^ k][:-48]
                         for i, row in enumerate(q.rows)), "archive or query changed")
            digest.update(bytes.fromhex(q.digest()))
            selected = [None]*4
            for i in q.order:
                selected[i] = lookup(q.rows[i][:-32])
            pages = []
            for addr, pair in selected:
                audit(pair)
                pages.append(pair)
                addresses.append(addr)
                hits += tuple(sorted(addr)) == expected
            group.append(pages)
        groups.append(group)
    return Panel(groups, addresses, dict(inventory=digest.hexdigest(), rows=len(addresses),
                                        both_pages=hits, symmetry_checks=len(addresses)))


def views(layouts):
    return {key: capture([[(x.q, x.pages) for x in layout[key]] for layout in layouts], four=True)
            for key in VARIANTS}


def compare_views(panels):
    original = panels["fresh"]
    for name in ("common", "split", "unseen"):
        view = panels[name]
        need(original.addresses == view.addresses and
             list(map(counts, original.pages())) == list(map(counts, view.pages())),
             "slot or ID intervention changed retrieval or counts")
    altered = panels["distractors"]
    n = len(original.addresses)
    tallies = Counter(dict.fromkeys(("changed_selection", "missing", "unequal_additions", "same",
                                     "different", "norm_lower", "norm_higher", "norm_same"), 0))
    for a, b, x, y in zip(original.addresses, altered.addresses,
                          original.pages(), altered.pages(), strict=True):
        if a != b:
            tallies["changed_selection"] += 1
            continue
        status, diff = displacement(x, y)
        tallies[status] += 1
        if diff is not None:
            tallies["norm_lower" if diff < 0 else "norm_higher" if diff > 0 else "norm_same"] += 1
    matched = tallies["same"] + tallies["different"]
    need(sum(tallies.values()) == n+matched and tallies["norm_same"] >= tallies["same"],
         "displacement audit")
    return dict(rows=n, matched_additions=matched, **tallies)
