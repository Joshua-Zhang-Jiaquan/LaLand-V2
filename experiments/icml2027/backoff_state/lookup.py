"""Index a prefilled prefix once, then append up to 256 accepted tokens."""

import numpy as np

from copy_path import LIMIT, require
from . import EMPTY, START, TARGETS, token


class Index:
    def __init__(self, prefix):
        require(type(prefix) is np.ndarray and prefix.dtype == np.dtype("<u4")
                and prefix.ndim == 1 and 4 <= len(prefix) <= START and prefix.max() < LIMIT,
                "invalid prefill")
        self.prefix = prefix.copy()
        self.tables = []
        # 18 bits per ID. Stable sorting retains chronology within equal keys.
        for j in (1, 2, 3):
            size = len(prefix)-j
            keys = np.zeros(size, dtype=np.uint64)
            for offset in range(j):
                keys <<= 18
                keys |= prefix[offset:offset+size]
            idx = np.argsort(keys, kind="stable")
            self.tables.append((keys[idx], (idx+j).astype(np.uint32), {}))
        self.last = prefix[-3:].tolist()
        self.position = len(prefix)

    def _entries(self):
        key = 0
        for i, x in enumerate(reversed(self.last)):
            key |= x << (18*i)
            yield self.tables[i], key

    def lookup(self):
        rows = []
        for (keys, positions, recent), key in self._entries():
            row = recent.get(key, ())
            if len(row) < 4:
                end = int(keys.searchsorted(np.uint64(key), side="right"))
                for i in range(end-1, max(-1, end-5+len(row)), -1):
                    if int(keys[i]) != key:
                        break
                    p = int(positions[i])
                    row += ((p, int(self.prefix[p])),)
            rows.append(row)
        return tuple(rows)

    def append(self, y):
        require(self.position < len(self.prefix)+TARGETS, "too many accepted IDs")
        token(y)
        for (_, _, recent), key in self._entries():
            recent[key] = ((self.position, y),) + recent.get(key, ())[:3]
        self.last = [*self.last[1:], y]
        self.position += 1


def crop(rows, left):
    return tuple(tuple((p, y) for p, y in row if p-j >= left)
                 for j, row in enumerate(rows, 1))


def scan(prefix, origin=0):
    """Independent scan of the visible IDs. Origin preserves absolute positions."""
    result = []
    for j in (1, 2, 3):
        if j == 1:
            matches = np.flatnonzero(prefix[:-1] == prefix[-1]) + 1
        else:
            matches = matches[matches >= j]
            matches = matches[prefix[matches-j] == prefix[-j]]
        result.append(tuple((p+origin, int(prefix[p])) for p in matches[:-5:-1].tolist()))
    return tuple(result)


def verified(prefix, observed, gates, cut):
    """The caller supplies the same audited intact gate for every view."""
    require(len(observed) == len(gates) == TARGETS and 0 <= cut <= len(prefix)-4,
            "incomplete suffix or buffer")
    reader = Index(prefix)
    visible = np.empty(len(prefix)+TARGETS, dtype=prefix.dtype)
    visible[:len(prefix)] = prefix
    full, buffer = [], []
    for i, gate in enumerate(gates):
        t = len(prefix)+i
        if gate:
            row = recent = EMPTY
        else:
            row = reader.lookup()
            recent = crop(row, cut)
            require(row == scan(visible[:t]) and recent == scan(visible[cut:t], cut),
                    "prefix scan mismatch")
        full.append(row)
        buffer.append(recent)
        visible[t] = token(observed[i])
        reader.append(observed[i])
    return full, buffer
