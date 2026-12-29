"""One shared BF16 cast per streamed row, with or without saved lexical ranks."""

from contextlib import contextmanager
from dataclasses import astuple

from architecture import lexical, network
from confirmation_training.binding import bind
from data import check
from route_replay.runtime import Counts, Research as Plan
from stream_cast.candidate import Research as Cast


MODES = ("native", "saved")


class Student(Plan, Cast):
    """Native and saved use the same projections, optimizer and input placement."""

    _counting = None

    def __init__(self, cfg, mode):
        check(
            mode in MODES
            and cfg.retrieval == "lexical"
            and cfg.supervision == "none"
            and cfg.archive == "device",
            "expected streamed lexical fixture",
        )
        super().__init__(cfg)
        self.mode = mode
        self.visits = []

    @contextmanager
    def native_row(self):
        check(self._counting is None, "nested native row")
        self._counting = Counts()
        try:
            yield self._counting
        finally:
            self._counting = None

    @contextmanager
    def one_row(self):
        # The existing stream adapter enters once per clean row and exits after backward.
        check(
            self.mode in MODES and self._route is None and self._lease is None,
            "unexpected route or cast scope",
        )
        route = self.route_row if self.mode == "saved" else self.native_row
        with route() as work, super().one_row() as usage:
            yield usage
        check(
            self._route is None and self._lease is None and self._counting is None, "unreleased row"
        )
        self.visits.append(work)

    def prepare(self, *args, **kwargs):
        if self.mode == "saved":
            check(self._route is not None, "missing saved row")
            return super().prepare(*args, **kwargs)
        check(
            self._counting is not None and self._lease is not None and self._route is None,
            "missing native row",
        )
        return bind(network.Model.prepare, lexical=self)(self, *args, **kwargs)

    def lookup(self, *args, **kwargs):
        # Count visits at exactly the lexical lookup, including backward reentry.
        check(self._counting is not None and self.mode == "native", "unexpected lexical call")
        result = lexical.lookup(*args, **kwargs)
        if self._lease.forward_done:
            self._counting.replay += 1
        else:
            self._counting.forward += 1
        return result

    def take(self, rows, positions, segment):
        """Validate each lifetime before reducing counts, then discard row records."""
        check(len(self.visits) == rows and positions % segment == 0, "missing route observations")
        cuts = positions // segment
        saved = int(self.mode == "saved")
        expected = Counts(
            builds=saved, forward=cuts, replay=cuts, bytes=saved * positions, backward=saved
        )
        check(all(q == expected for q in self.visits), "unexpected flat checkpoint visits")
        result = [sum(field) for field in zip(*(astuple(v) for v in self.visits), strict=True)]
        self.visits.clear()
        return result
