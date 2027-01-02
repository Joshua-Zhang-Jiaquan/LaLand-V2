"""Readable oracle for generated correctness checks. Intended for small streams."""

import numpy as np


def bucket(history):
    """One independent lexical key computed from a complete, chronological tuple."""
    mask = 2**32 - 1
    h = 2166136261
    for word in reversed(history):
        h = ((h ^ int(word)) * 16777619) & mask
    h = ((h ^ (h >> 16)) * 0x85EBCA6B) & mask
    h = ((h ^ (h >> 13)) * 0xC2B2AE35) & mask
    return (h ^ (h >> 16)) % 32768


def bits(code, start):
    """Pack 12 consecutive low-to-high bits, wrapping after bit 63."""
    return sum(((int(code) >> ((start + j) % 64)) & 1) << j for j in range(12))


class Reference:
    """Store only visited buckets. Each occurrence is kept in every eligible table."""

    def __init__(self):
        self.words, self.codes = [], []
        self.tables = [{} for _ in range(12)]
        self.count, self.last = {}, {}

    def _keys(self, code):
        yield from (bucket(self.words[-n:]) if len(self.words) >= n else None
                    for n in (1, 2, 4, 8))
        yield from (bits(code, offset) for offset in (0, 16, 32, 48, 8, 24, 40, 56))

    def append(self, word, code):
        t = len(self.words)
        for table, key in zip(self.tables, self._keys(code), strict=True):
            if key is not None:
                table[key] = [t, *table.get(key, [])[:7]]
        self.words.append(int(word))
        self.codes.append(int(code))
        self.last[int(word)] = t
        self.count[int(word)] = self.count.get(int(word), 0) + 1

    def _read(self, code, begin, end):
        result = np.full((end - begin, 8), -1, np.int32)
        keys = list(self._keys(code))
        for i in range(begin, end):
            found = self.tables[i].get(keys[i], [])
            if i < 4:
                n = 2**i
                found = [p for p in found if self.words[p-n:p] == self.words[-n:]]
            result[i-begin, :len(found)] = found
        return result

    def lexical(self):
        result = np.full((4, 8), -1, np.int32)
        for row, n in enumerate((1, 2, 4, 8)):
            if n <= len(self.words):
                history = self.words[-n:]
                candidates = self.tables[row].get(bucket(history), [])
                hits = [p for p in candidates if self.words[p-n:p] == history]
                result[row, :len(hits)] = hits
        return result

    def first(self, code):
        return self._read(code, 0, 8)

    def second(self, code):
        return self._read(code, 8, 12)

    def evidence(self, positions, code):
        """Check all candidate suffix lengths by slicing the committed history."""
        words = np.zeros(len(positions), np.uint32)
        prior = np.zeros(len(positions), np.uint64)
        exact = np.zeros(len(positions), np.int32)
        agreement = np.zeros(len(positions), np.int32)
        t = len(self.words)
        for i, pos in enumerate(positions):
            p = int(pos)
            if p == -1:
                continue
            if not 0 <= p < t:
                raise ValueError("invalid position")
            words[i], prior[i] = self.words[p], self.codes[p]
            exact[i] = max(k for k in range(min(p, 16)+1)
                           if self.words[p-k:p] == self.words[t-k:t])
            agreement[i] = 64 - (int(code) ^ self.codes[p]).bit_count()
        return words, prior, exact, agreement

    def stats(self, words):
        return (np.array([self.count.get(int(w), 0) for w in words], np.uint32),
                np.array([self.last.get(int(w), -1) for w in words], np.int32))
