"""Private bindings of native update functions. No global dependency replacement."""

from contextlib import ExitStack
from dataclasses import replace
from confirmation_schedule.runtime import OrderedBundle

import torch
from confirmation_training import runtime
from confirmation_training.binding import bind
from data import check
from stream_cast.candidate import Conventional, Research
from training import train


class CpuAutocast:
    """Enable the BF16 dispatch path only during the generated CPU rehearsal."""

    @staticmethod
    def autocast(kind, *, dtype, cache_enabled, enabled):
        check(
            kind == "cpu" and not enabled and not cache_enabled and dtype == torch.bfloat16,
            "wrong CPU rehearsal mode",
        )
        return torch.autocast("cpu", dtype=dtype, cache_enabled=False)

    def __getattr__(self, k):
        return getattr(torch, k)


class Update:
    """End each row scope before loading the next, including the final optimizer boundary."""

    def __init__(self, inputs, *, reuse, cpu=False):
        check(type(cpu) is type(reuse) is bool, "explicit treatment required")
        self.inputs = inputs
        self.cpu = cpu
        self.reuse = reuse
        self.observations = []
        self.visited = []
        self.native = bind(train.update, backward=self.backward)

    def backward(
        self,
        net,
        bundle,
        begin,
        portion,
        step,
        batch,
        device,
        recipe,
        packed,
        extra=None,
        trace=None,
    ):
        check(
            not packed
            and recipe.policy is None
            and device.type == ("cpu" if self.cpu else "cuda")
            and isinstance(net.module, (Research, Conventional)) == self.reuse,
            "wrong streaming policy, model or backend",
        )
        self.observations = []
        self.visited = []
        with ExitStack() as scope:

            def inputs(data, start, indices, cursor, where, config):
                scope.close()
                check(
                    len(indices) == 1 and indices[0] not in self.visited, "duplicate or packed row"
                )
                result = self.inputs(data, start, indices, cursor, where, config)
                self.visited.append(indices[0])
                if self.reuse:
                    self.observations.append(scope.enter_context(net.module.one_row()))
                return result

            deps = dict(inputs=inputs)
            if self.cpu:
                deps["torch"] = CpuAutocast()
            backward = bind(train.backward, **deps)
            value = backward(
                net, bundle, begin, portion, step, batch, device, recipe, packed, extra, trace
            )
        check(
            self.visited
            == list(range(train.dist.get_rank(), len(portion), train.dist.get_world_size())),
            "incomplete streamed placement",
        )
        check(
            not self.reuse
            or (
                net.module._lease is None
                and len(self.observations) == len(self.visited)
                and all(
                    z.casts == z.backward == 1 and z.replay > 0 and z.forward > 0
                    for z in self.observations
                )
            ),
            "incomplete streamed replay",
        )
        return value


class SyntheticUpdate(runtime.Update):
    """Keep the original address and rank-order checks on the generated 16K profile."""

    def __init__(self, rank, reuse):
        from transfer_readiness import capacity

        super().__init__(capacity.SCHEDULE, rank)
        self.expected = replace(capacity.recipes(capacity.ANCHOR)[1], policy=None)
        self.bound = Update(self.inputs, reuse=reuse)
        self.native = self.bound.native

    def __call__(self, net, opt, bundle, begin, width, batch, step, device, recipe, extra, trace):
        from transfer_qualify import fixture

        check(
            device.type == "cuda"
            and type(extra) is fixture.SyntheticTargets
            and type(bundle) is OrderedBundle
            and type(bundle.original) is fixture.Generated
            and width == fixture.WIDTH
            and batch == fixture.BATCH
            and 1 <= step <= fixture.STEPS
            and recipe == self.expected,
            "expected the generated streamed S17 profile",
        )
        return super().__call__(
            net, opt, bundle, begin, width, batch, step, device, recipe, extra, trace
        )
