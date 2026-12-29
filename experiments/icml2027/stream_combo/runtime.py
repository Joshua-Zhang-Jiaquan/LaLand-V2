"""Compose the existing CPU treatments without changing either model or trainer."""

from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from types import SimpleNamespace

import architecture
from confirmation_training.binding import bind
from data import check
from projection_grad import candidate as pad
from route_replay import ddp
from route_replay.runtime import Research as Plan
from stream_cast import candidate as cast
from training import train


class PlanCast(Plan, cast.Research):
    """Prepare ranks before the checkpointed forward, then reuse the row cast."""


class PlanPad(Plan, pad.Research):
    """The same path with padding at the first-order gradient edge."""


CELLS = {
    "native": architecture.Model,
    "plan": Plan,
    "cast": cast.Research,
    "plan_cast": PlanCast,
    "pad": pad.Research,
    "plan_pad": PlanPad,
}


def closed(model):
    check(
        getattr(model, "_route", None) is None and getattr(model, "_lease", None) is None,
        "row resource left active",
    )


@contextmanager
def add_cast(model, scope, counts, original, trace, phase):
    """Enter after no_sync and routing, unwind the cast before releasing ranks."""
    with original(trace, phase):
        if phase == "forward":
            check(model._lease is None, "stale cast")
            witness = getattr(model, "witness", {})
            counts.append((scope.enter_context(model.one_row()), witness.get("backward", 0)))
        yield
        if phase == "backward":
            scope.close()
            c, start = counts[-1]
            check(
                model._lease is None
                and c.casts == c.backward == 1
                and c.forward > 0
                and c.replay > 0
                and c.bytes == 2 * model.cfg.text_vocab * model.table.weight.shape[1],
                "missing vocabulary replay",
            )
            if isinstance(model, pad.Research):
                check(
                    model.witness["backward"] - start == c.forward,
                    "each original vocabulary projection needs exactly one derivative",
                )


def dispatch(net, opt, data, settings, step):
    model = net.module
    closed(model)
    is_cast = isinstance(model, cast.Research)
    counts = []
    with ExitStack() as scope:

        def inject(fn, **deps):
            if fn == train.backward:
                ref = deps["execution"].section

                def section(trace, phase):
                    return add_cast(model, scope, counts, ref, trace, phase)

                deps["execution"] = SimpleNamespace(section=section)
            else:
                check(fn == train.update, "unexpected hook")
            return bind(fn, **deps)

        run = bind(ddp._update, bind=inject) if is_cast else ddp._update
        (inputs, grads, boundary), plans = run(net, opt, data, settings, step)
    closed(model)
    check(
        len(plans) == ddp.ROWS * isinstance(model, Plan) and len(counts) == ddp.ROWS * is_cast,
        "missed operator or row",
    )
    return inputs, grads, boundary, [asdict(c) for c in plans], [asdict(c) for c, _ in counts]
