"""Compare row optimizations under the existing private two-rank CPU driver."""

if __name__ == "__main__":
    import sys
    from generated_step.local import launch

    sys.stdout.buffer.write(launch("joint"))
    raise SystemExit(0)

from contextlib import contextmanager, ExitStack
from dataclasses import asdict
from hashlib import sha256
import json

from confirmation_training.binding import bind
import row_projection
import state_device
import state_route
from stream_cast.candidate import require
from training import train
from . import driver


def _treatment(projection, routes):
    """Give only the candidate a different row lifetime in a private function copy."""
    counts = []

    class Capture(driver._Capture):
        def row(self, ddp, members, rows, linked, seeds, hidden):
            @contextmanager
            def wrap(net):
                with ExitStack() as stack:
                    base = stack.enter_context(state_device.row_scope(net))
                    p = (
                        stack.enter_context(row_projection.reuse(net))
                        if projection
                        else None
                    )
                    r = (
                        stack.enter_context(state_route.row_scope(net, rows[0]))
                        if routes
                        else None
                    )
                    yield base
                counts.append(
                    dict(
                        projection=asdict(p) if projection else None,
                        routes=asdict(r) if routes else None,
                    )
                )

            row = contextmanager(bind(driver._Capture.row.__wrapped__, row_scope=wrap))
            return row(self, ddp, members, rows, linked, seeds, hidden)

    update = bind(driver._update, _Capture=Capture)
    trajectory = bind(driver._trajectory, _update=update)
    report = bind(driver.run, _trajectory=trajectory)()
    require(
        len(counts) == 6 and all(x == counts[0] for x in counts),
        "inconsistent per-row counters",
    )
    return report, train.consensus(counts[0])


def run():
    baseline = driver.run()
    require(all(r["exact"] for r in baseline["comparisons"]), "baseline diverged")
    totals = {}
    for name, p, r in (
        ("projection", True, False),
        ("routes", False, True),
        ("both", True, True),
    ):
        actual, counts = _treatment(p, r)
        require(actual == baseline, "row treatment changed a D2 update or restart")
        totals[name] = counts
    require(
        totals["both"]
        == dict(
            projection=totals["projection"]["projection"],
            routes=totals["routes"]["routes"],
        ),
        "resource counts changed",
    )
    encoded = (
        json.dumps(baseline, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode()
    return train.consensus(
        dict(
            version="generated-joint-v1",
            synthetic=True,
            approved=False,
            seed=42,
            arm="D2",
            backend="gloo",
            world=2,
            width=256,
            batch=4,
            trajectory=sha256(encoded).hexdigest(),
            exact=True,
            counts_per_row=totals,
            steps=baseline["steps"],
            torch=baseline["torch"],
            objectives=[
                v["metrics"]["objective"]
                for v in baseline["modes"]["native"]["updates"]
            ],
        )
    )


_rank = bind(driver._rank, run=run)
