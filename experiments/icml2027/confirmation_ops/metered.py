"""Rebind the registered training launcher only at the worker constructor."""

import os
from confirmation_training import gates, launcher, registration
from confirmation_training.__main__ import parser
from confirmation_training.binding import bind
from confirmation_training.worker import Worker
from data import check
from finalist_dev.records import _json
from long_training import contract as c, policy
from training import execution, train

from . import matrix_meter


class ObservedWorker(Worker):
    pending = None

    def advance(self, step, data, begin, trace=None):
        replay = step == self.s.replay
        if trace is not None:
            check(replay and self.pending is None, "unexpected sampled training pass")
            metrics = super().advance(step, data, begin, trace)
            self.pending = execution.reduce_ops([dict(ops=trace.ops)])["total"]["matrix_flops"]
            check(matrix_meter.valid(self.pending), "empty sampled update")
            return metrics
        check(replay == (self.pending is not None), "unpaired restore")
        with policy.trace_factory(self.recipe), matrix_meter.Meter() as meter:
            metrics = super().advance(step, data, begin)
        parts = train.gather((self.rank, meter.total, self.pending))
        metrics["matrix_work"] = matrix_meter.combine(parts, replay)
        self.pending = None
        return metrics


def main():
    os.umask(0o077)
    a = parser().parse_args()
    check(a.action == "run", "only approved training")
    packet = _json(a.packet.read_bytes())
    lock = c.checked_plan(a.lock, a.approved)
    reg = registration.Registration(packet, lock, a.registered, a.expected, a.approved).verify()
    arm = reg.run(a.run_id)
    paths = gates.layout(a.results.resolve(), arm)
    grant = c.checked_plan(a.grant, a.grant_sha256)
    launch = bind(launcher.run, Worker=ObservedWorker)
    launch(
        paths,
        arm,
        grant,
        a.grant_sha256,
        a.data.resolve(),
        a.teacher.resolve() if a.teacher else None,
    )


if __name__ == "__main__":
    main()
