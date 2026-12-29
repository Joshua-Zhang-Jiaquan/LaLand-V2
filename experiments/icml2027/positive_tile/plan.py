"""One row, one snapshot and a bounded number of requests. No model or token inputs."""

from collections import Counter, defaultdict
from typing import NamedTuple


class Request(NamedTuple):
    start: int
    length: int
    skip: tuple
    project: bool

    @property
    def kept(self):
        return self.length - len(self.skip)


def settings(tile, mode):
    if type(tile) is not int or tile <= 0 or mode not in ("batch", "factor"):
        raise ValueError("a positive tile size and batch or factor mode are required")


def request(start, end, stop, holes, mode):
    if not 0 <= start < end <= stop:
        raise ValueError("invalid local boundary")
    # A later query cannot change whether this contraction factors into page products.
    skip = tuple(sorted(i - start for i in holes if start <= i < end))
    if len(skip) != len(set(skip)):
        raise ValueError("duplicate exclusion")
    return Request(start, end - start, skip, mode == "factor" and end == stop)


class Pack(NamedTuple):
    ids: tuple
    visible: tuple
    retained: tuple
    selected: tuple
    projected: tuple


class Layout(NamedTuple):
    pages: tuple
    groups: tuple
    work: dict


def layout(requests, offsets):
    """Group by local shape. All addresses index a concatenation of visible raw views."""
    groups = defaultdict(list)
    projected = {}
    work = Counter()
    for index, r in enumerate(requests):
        groups[(r.length, r.kept, r.project)].append((index, r))
    packed = []
    for (width, kept, share), rows in groups.items():
        indices, visible, retained, selected, ids = [], [], [], [], []
        for j, (index, r) in enumerate(rows):
            ids.append(index)
            offset = offsets[r.start]
            for i in range(width):
                page = offset + i
                visible.append(page)
                if i in r.skip:
                    continue
                retained.append(page)
                selected.append(j * width + i)
                if share:
                    indices.append(projected.setdefault(page, len(projected)))
        if len(retained) != kept * len(ids):
            raise ValueError("local membership drift")
        work["factored_terms" if share else "direct_pages"] += len(retained)
        work["groups"] += 1
        packed.append(
            Pack(tuple(ids), tuple(visible), tuple(retained), tuple(selected), tuple(indices))
        )
    work["unique_locals"] = len(requests)
    work["projected_pages"] = len(projected)
    return Layout(tuple(projected), tuple(packed), dict(work))
