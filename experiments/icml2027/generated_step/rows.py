"""Deterministic, disk-free inputs for a synthetic D2 update at the 131K boundary."""

from dataclasses import dataclass, field
from hashlib import sha256
import json

import numpy as np

FIRST, LAST = 10883, 11002
SEED, CUE = 42, 8


@dataclass(frozen=True, slots=True)
class Generated:
    """One global update with two serial rows per rank. Row indices start at zero."""

    step: int
    tiny: bool = field(default=False, kw_only=True)
    begin = 0

    def __post_init__(self):
        if type(self.step) is not int or not FIRST <= self.step <= LAST:
            raise ValueError("expected a generated step in 10883..11002")
        if type(self.tiny) is not bool:
            raise ValueError("tiny must be a bool")

    @property
    def width(self):
        return 256 if self.tiny else 131072

    @property
    def _linked(self):
        shift = self.step - FIRST
        if self.tiny:
            return (shift % 4,)
        # Nonpacked assignment is rank + slot * 8, two links per slot.
        return tuple((shift + 2 * j) % 8 + (j // 2) * 8 for j in range(4))

    @property
    def rows(self):
        """Return fresh objective metadata. Each range is half-open."""
        end = self.width
        start = end - (16 if self.tiny else 64)
        linked = self._linked
        return [
            dict(task="linked", answers=[(start, end)])
            if i in linked else dict(task="plain", answers=[])
            for i in range(4 if self.tiny else 16)
        ]

    def get(self, index):
        """Materialize one writable (int64 IDs, bool answer mask) pair in global order."""
        if type(index) is not int or not 0 <= index < (4 if self.tiny else 16):
            raise IndexError("invalid generated row")
        seed = np.random.SeedSequence([SEED, self.step, index])
        rng = np.random.Generator(np.random.PCG64(seed))
        ids = rng.integers(16, 96 if self.tiny else 248070, self.width, dtype=np.int64)
        mask = np.zeros(self.width, dtype=np.bool_)
        for start, end in self.rows[index]["answers"]:
            early = self.width // 8
            ids[start - CUE : end] = ids[early : early + CUE + end - start]
            mask[start:end] = True
        return ids, mask

    def digest(self):
        """Commit to canonical metadata and every global row, without retaining the batch."""
        header = dict(
            version="generated-step-v1", seed=SEED, step=self.step,
            tiny=self.tiny, width=self.width, rows=self.rows,
        )
        raw = json.dumps(header, sort_keys=True, separators=(",", ":")).encode("ascii")
        h = sha256(raw + b"\n")
        for index in range(len(header["rows"])):
            ids, mask = self.get(index)
            h.update(ids.astype("<i8", copy=False))
            h.update(mask.view(np.uint8))
        return h.hexdigest()
