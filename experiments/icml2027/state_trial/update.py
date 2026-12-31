"""Private bindings into training.train.backward and the synchronized timing boundary."""

from contextlib import ExitStack, contextmanager

import torch

from confirmation_training.binding import bind
from training import train
from vocab_qualify.protocol import check


class _Rows:
    """Enter the observer inside the existing DDP context for each entire row."""

    sequence = ("inputs", "targets", "forward", "backward") * 2

    def __init__(self, net, capture, extra):
        self.net, self.capture, self.extra = net, capture, extra
        self.stack = ExitStack()
        self.calls = 0
        self.pending = self.teacher = None
        request = getattr(net.module, "_candidate", None)
        self.make_inputs = train.inputs if request is None else request.inputs

    def inputs(self, bundle, begin, members, step, device, recipe):
        check(self.pending is None and self.calls in (1, 5), "overlapping inputs")
        rows, linked, seeds = self.make_inputs(bundle, begin, members, step, device, recipe)
        self.pending = members, rows, linked, seeds
        self.indices = [begin + j for j in members]
        return rows, linked, seeds

    def targets(self, bundle, indices, rows, seeds):
        check(
            self.calls in (2, 6)
            and self.teacher is None
            and indices == self.indices
            and rows is self.pending[1]
            and seeds is self.pending[3],
            "wrong teacher call",
        )
        options = self.extra(bundle, indices, rows, seeds)
        check(set(options) == {"teacher", "seeds"} and options["seeds"] is seeds, "target options")
        self.teacher = options["teacher"]
        return options

    @contextmanager
    def section(self, trace, phase):
        check(self.calls < 8 and self.sequence[self.calls] == phase, "unexpected row phase")
        self.calls += 1
        if phase == "forward":
            self.stack.enter_context(self.capture.row(self.net, *self.pending, self.teacher))
        with train.execution.section(trace, phase):
            yield
        if phase == "backward":
            self.stack.close()
            self.pending = self.teacher = None

    def backward(self, data, begin, portion, step, batch, device, recipe, trace, dist, torch_api):
        run = bind(train.backward, execution=self, inputs=self.inputs, dist=dist, torch=torch_api)
        try:
            with self.stack:
                stat = run(
                    self.net,
                    data,
                    begin,
                    portion,
                    step,
                    batch,
                    device,
                    recipe,
                    False,
                    self.targets,
                    trace,
                )
                check(self.calls == 8 and self.pending is None, "incomplete row coverage")
                return stat
        finally:
            self.pending = self.teacher = None


def _step(
    net,
    opt,
    data,
    begin,
    n,
    b,
    step,
    device,
    recipe,
    extra,
    trace,
    *,
    capture,
    clock,
    reset,
    synchronize,
    dist=train.dist,
    torch_api=torch,
):
    """Match the streamed train.update math. Only tests substitute the process group and autocast."""
    dist.barrier()
    clock.begin(reset)
    portion = data.rows[begin : begin + b]
    check(len(portion) == b == 2 * dist.get_world_size(), "two serial rows required")
    batch = train.Batch.from_rows(portion, n)
    opt.zero_grad(set_to_none=True)
    try:
        stat = _Rows(net, capture, extra).backward(
            data, begin, portion, step, batch, device, recipe, trace, dist, torch_api
        )
        with train.execution.section(trace, "clip"):
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        with train.execution.section(trace, "optimizer"):
            opt.step()
        seconds = clock.stop(synchronize)
        elapsed_t = torch.tensor(seconds, device=device, dtype=torch.float64)
        dist.all_reduce(elapsed_t, op=dist.ReduceOp.MAX)
        elapsed = elapsed_t.item()
        elapsed_ns = clock.mark(elapsed)
        metrics = dict(
            **batch.report(stat.tolist(), recipe),
            throughput=n * b / elapsed,
            seconds=elapsed,
            grad=float(norm),
            width=n,
            batch=b,
            packed=None,
            lr=opt.param_groups[0]["lr"],
        )
        return metrics, seconds, elapsed_ns
    except BaseException:
        opt.zero_grad(set_to_none=True)
        raise
