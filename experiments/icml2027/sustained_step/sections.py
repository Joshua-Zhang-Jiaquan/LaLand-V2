"""Coarse warmup intervals without shape tracing, per-phase sync or extra updates."""

from contextlib import contextmanager
from time import perf_counter_ns
from types import SimpleNamespace

import torch

from confirmation_training.binding import bind
from state_trial import update
from vocab_qualify.protocol import check

PHASES = ("inputs", "targets", "forward", "backward") * 2 + ("clip", "optimizer")


class Sections:
    """Record only positions 9 through 16 inclusive, one whole rotation of linked rows."""

    def __init__(self, device):
        self.device = device
        self.stream = None
        if device.type == "cuda":
            self.stream = torch.cuda.current_stream(device)
            check(self.stream == torch.cuda.default_stream(device), "unexpected device stream")
        self.samples = []
        self.pending = None

    def _mark(self):
        if self.stream is None:
            return perf_counter_ns()
        check(torch.cuda.current_stream(self.device) == self.stream, "default stream changed")
        event = torch.cuda.Event(enable_timing=True)
        event.record(self.stream)
        return event

    @contextmanager
    def section(self, trace, phase):
        i = len(self.samples)
        check(trace is None and self.pending is None and i < len(PHASES)
              and PHASES[i] == phase, "wrong warmup event order")
        self.pending = self._mark()
        yield
        self.samples.append((self.pending, self._mark()))
        self.pending = None

    def finish(self):
        # The caller has synchronized the update once through the original clock.
        check(len(self.samples) == len(PHASES) and self.pending is None,
              "missing warmup section")
        if self.stream is None:
            return [(end - start) / 1e9 for start, end in self.samples]
        return [start.elapsed_time(end) / 1000.0 for start, end in self.samples]

    def bind_step(self):
        """Use the existing update and row observer, with private references only."""
        observer = self

        class TimedRows(update._Rows):
            @contextmanager
            def section(self, trace, phase):
                # Keep the original DDP/row lease context outside the two event marks.
                # Leave trace=None so no operator counting or mass audit is activated.
                with super().section(trace, phase), observer.section(trace, phase):
                    yield

        observed = SimpleNamespace(execution=self, Batch=update.train.Batch)
        return bind(update._step, train=observed, _Rows=TimedRows)
