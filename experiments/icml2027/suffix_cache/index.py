"""Exact continuation index over the last H observed tokens.

A posting is the absolute zero-based position of an observed successor.
Overlapping keys are valid. Cropping discards old keys and also bounds the
left context available for extending each surviving match.
"""


class Index:
    """Expected constant-time append and lookup, with O(horizon) live entries."""

    __slots__ = ("_horizon", "_position", "_ring", "_postings")

    def __init__(self, horizon: int):
        if type(horizon) is not int or horizon < 16:
            raise ValueError("horizon must be an integer of at least 16 tokens")
        self._horizon = horizon
        self._position = 0
        self._ring: list[int] = []
        self._postings: dict[tuple[int, int, int, int], tuple[int, ...]] = {}

    @property
    def position(self) -> int:
        """Number of observed tokens, including those which have expired."""
        return self._position

    def _key(self, stop: int) -> tuple[int, int, int, int]:
        # Until the first wrap, stop >= 4 and the occupied prefix is contiguous.
        # Thereafter negative list indices wrap within the full H-slot ring.
        i = stop % self._horizon
        ring = self._ring
        return ring[i - 4], ring[i - 3], ring[i - 2], ring[i - 1]

    def append(self, token: int) -> None:
        """Expose a successor only after its actual clean ID has been observed."""
        if type(token) is not int or token < 0:
            raise ValueError("expected a nonnegative integer token ID")
        p = self._position
        h = self._horizon
        table = self._postings
        if p >= h:
            # Exactly one four-token key crosses the left boundary. Its
            # successor may already have fallen out of the newest four.
            expired = p - h + 4
            key = self._key(expired)
            previous = table[key]
            if previous[-1] == expired:
                if len(previous) == 1:
                    del table[key]
                else:
                    table[key] = previous[:-1]
            self._ring[p % h] = token
        else:
            self._ring.append(token)
        if p >= 4:
            # The slot at p is disjoint from its preceding four IDs. An older
            # posting can never outlive the four newer ones that displaced it.
            key = self._key(p)
            table[key] = (p,) + table.get(key, ())[:3]
        self._position = p + 1

    def lookup(self) -> tuple[tuple[int, int, int], ...]:
        """Return every shortlisted (position, successor ID, length), newest first."""
        p = self._position
        if p < 5:
            return ()
        h = self._horizon
        left = max(0, p - h)
        key = self._key(p)
        ring = self._ring
        matches = []
        # Dict lookup compares complete tuples on hash collisions. Confirm
        # each posting against the actual retained IDs before extending it.
        for s in self._postings.get(key, ()):
            if not left + 4 <= s < p or self._key(s) != key:
                raise RuntimeError("stale or inconsistent continuation posting")
            length = 4
            limit = min(16, s - left)
            while length < limit and ring[(s - length - 1) % h] == ring[(p - length - 1) % h]:
                length += 1
            matches.append((s, ring[s % h], length))
        return tuple(matches)
