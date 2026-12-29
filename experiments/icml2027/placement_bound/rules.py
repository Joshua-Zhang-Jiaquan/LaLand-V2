"""ID-equivariance constraints for simultaneous displacements inside fixed retrieved pages."""

from itertools import combinations


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def first(values):
    """First-occurrence indices. A sentinel can never be renamed to an ID."""
    seen = {}
    out = []
    for j, t in enumerate(values):
        need(type(t) is int and -1 <= t < 248070, "expected ID or missing page")
        out.append(seen.setdefault(t, j) if t >= 0 else -1)
    return tuple(out)


def relations(values):
    """Independent full equality matrix encoded as bit rows, with missing rows zero."""
    masks = {}
    for k, key in enumerate(values):
        if key >= 0:
            masks[key] = masks.get(key, 0) | (1 << k)
    return tuple(masks.get(t, 0) for t in values)


def same_class(left, right, gold):
    """Check the actual renaming and its inverse. Missing slots stay fixed."""
    direct = {}
    inverse = {}
    for a, b in zip(left, right, strict=True):
        if min(a, b) < 0:
            if a != b:
                return False
        elif direct.setdefault(a, b) != b or inverse.setdefault(b, a) != a:
            return False
    need(
        direct.get(gold) not in (None, gold)
        and inverse.get(gold) not in (None, gold)
        and all(inverse[b] == a for a, b in direct.items()),
        "first ID must move under relabeling",
    )
    return True


def patterns(views, gold):
    need(
        len(views) in (2, 4)
        and all(v.count(gold) == 1 for v in views)
        and len({v.index(gold) for v in views}) == len(views),
        "missing unique displacement",
    )
    categories = [first(v) for v in views]
    raw = [relations(v) for v in views]
    for i, j in combinations(range(len(views)), 2):
        need(
            (categories[i] == categories[j])
            == (raw[i] == raw[j])
            == same_class(views[i], views[j], gold),
            "different equivalence relations",
        )
    return categories


def refine(coarse, fine):
    groups = {}
    for a, b in zip(coarse, fine, strict=True):
        need(groups.setdefault(b, a) == a, "invalid refinement")


def classify(query, pairs, gold, both):
    """Keep the same query, page slots, support, retrieval order and position in every view."""
    need(
        type(both) is bool
        and type(gold) is int
        and 0 <= gold < 248070
        and len(query) == 16
        and all(t >= 0 and t != gold for t in query)
        and all(len(p) == 2 and all(len(row) == 16 for row in p) for p in pairs),
        "witness shape",
    )
    chosen = 0 if gold in pairs[0][0] else 1
    need(chosen == 0 or both, "target not on retained support")
    complete = [tuple(query) + tuple(p[0]) + tuple(p[1]) for p in pairs]
    kept = complete if both else [x[:32] + (-1,) * 16 for x in complete]
    local = [tuple(p[chosen]) for p in pairs]
    all_keys = patterns(complete, gold)
    selected = patterns(kept, gold)
    page = patterns(local, gold)
    repeat = [tuple(t >= 0 and t != i for i, t in enumerate(k)) for k in page]
    for v, r in zip(local, repeat, strict=True):
        need(r == tuple(x >= 0 and x in v[:i] for i, x in enumerate(v)), "repeat flag")
    refine(repeat, page)
    refine(page, selected)
    refine(selected, all_keys)
    return dict(
        raw=len(set(all_keys)),
        selected=len(set(selected)),
        page=len(set(page)),
        repeat=len(set(repeat)),
    )
