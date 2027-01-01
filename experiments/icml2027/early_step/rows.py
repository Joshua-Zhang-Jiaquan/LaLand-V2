"""Reproducible generated D2 inputs for the early packed and streamed windows."""

from dataclasses import dataclass
from hashlib import sha256
import json

import numpy as np

PACKED_FIRST, PACKED_LAST = 1, 120
STREAM_FIRST, STREAM_LAST = 8835, 8954
SEED, CUE = 42, 8


@dataclass(frozen=True, slots=True)
class Generated:
    """One synthetic global update. Row indices and the local bundle cursor start at zero."""

    step: int
    tiny: bool = False
    begin = 0

    def __post_init__(self):
        if type(self.step) is not int or not (
            PACKED_FIRST <= self.step <= PACKED_LAST or STREAM_FIRST <= self.step <= STREAM_LAST
        ):
            raise ValueError("expected an early diagnostic step in 1..120 or 8835..8954")
        if type(self.tiny) is not bool:
            raise ValueError("tiny must be a bool")

    @property
    def packed(self):
        return self.step <= PACKED_LAST

    @property
    def width(self):
        if self.tiny:
            return 128
        return 16384 if self.packed else 65536

    @property
    def batch(self):
        return (2 if self.tiny else 8) * (4 if self.packed else 2)

    def _answers(self, index):
        first = PACKED_FIRST if self.packed else STREAM_FIRST
        quartet, offset = divmod(index, 4)
        if offset == (self.step - first + quartet) % 4:
            return [(self.width - (16 if self.tiny else 64), self.width)]
        return []

    @property
    def rows(self):
        """Return fresh metadata in global order with half-open answer ranges."""
        result = []
        for i in range(self.batch):
            answers = self._answers(i)
            result.append(dict(task="linked" if answers else "plain", answers=answers))
        return result

    def get(self, index):
        """Return independent writable int64 IDs and bool answer flags for one global row."""
        if type(index) is not int or not 0 <= index < self.batch:
            raise IndexError("invalid generated row")
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([SEED, self.step, index])))
        ids = rng.integers(16, 96 if self.tiny else 248070, size=self.width, dtype=np.int64)
        mask = np.zeros(self.width, dtype=np.bool_)
        for start, end in self._answers(index):
            source = self.width // 8
            ids[start - CUE : end] = ids[source : source + CUE + end - start]
            mask[start:end] = True
        return ids, mask

    def digest(self):
        """SHA256 of the versioned header and all ordered rows, one row in memory at a time."""
        header = dict(
            version="early-step-v1",
            seed=SEED,
            step=self.step,
            tiny=self.tiny,
            packed=self.packed,
            width=self.width,
            rows=self.rows,
        )
        raw = json.dumps(header, sort_keys=True, separators=(",", ":")).encode("ascii")
        h = sha256(raw + b"\n")
        for i in range(self.batch):
            ids, mask = self.get(i)
            h.update(ids.astype("<i8", copy=False))
            h.update(mask.view(np.uint8))
        return h.hexdigest()
