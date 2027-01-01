"""Optional caller-owned event recorder. No imports from a device or model library."""

from contextlib import contextmanager


class Visit:
    """One row and direction. The caller owns stream checks, events and synchronization."""

    def __init__(self, mark):
        self._mark = mark
        self._records = []
        self._open = self._closed = False

    @contextmanager
    def _pair(self, expected, index=None):
        if self._open or self._closed:
            raise ValueError("nested or closed marker")
        if expected == 1:
            if type(index) is not int or index < 0 or (
                self._records and len(self._records[-1]) != 7
            ):
                raise ValueError("invalid segment or missing previous loss")
            self._records.append([index])
        if not self._records or len(self._records[-1]) != expected:
            raise ValueError("out-of-order method")
        row = self._records[-1]
        self._open = True
        row.append(self._mark())
        try:
            yield
        finally:
            # A non-reentrant checkpoint may stop inside the last call.
            # Preserve that exception for the checkpoint engine.
            row.append(self._mark())
            self._open = False

    def prepare(self, index):
        return self._pair(1, index)

    def denoise(self):
        return self._pair(3)

    def loss(self):
        return self._pair(5)

    def finish(self, seconds):
        """Convert marks relative to a single parent start after the existing update sync."""
        if self._closed or self._open or not self._records or len(self._records[-1]) != 7:
            raise ValueError("incomplete or closed visitor")
        self._closed = True
        return [[row[0], *(seconds(event) for event in row[1:])] for row in self._records]
