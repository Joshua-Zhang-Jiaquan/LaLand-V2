"""Use the frozen M write and revise only selected earlier address scores."""

from dataclasses import dataclass

from archive_read import _need
import rate_archive

from . import route

ARMS = route.ARMS


@dataclass(frozen=True, eq=False)
class Archive(rate_archive.Archive):
    """Keep the parent's M book and exact payload format for every policy."""

    policy: str

    def __post_init__(self):
        _need(type(self.policy) is str and self.policy in ARMS and self.name == "M",
              "expected an M archive and a registered read policy")
        super().__post_init__()

    def dot(self, current):
        return route.scores(self.book, self.values, current, self.policy)


def select(archive, policy):
    """Attach a read policy to an already closed M archive. No historical vectors required."""
    _need(type(archive) is rate_archive.Archive and archive.name == "M", "expected frozen M")
    return Archive(archive.name, archive.book, archive.values, archive.confidence, policy)


class Reader(rate_archive.Reader):
    """Preserve the original local opportunities, lexical support and score normalization."""

    def __init__(self, t, parent, recent, store, matrices):
        _need(type(store) is Archive, "missing read policy")
        super().__init__(t, parent, recent, store, matrices)
