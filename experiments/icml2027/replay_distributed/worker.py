"""One local CPU rank. Compare native DDP and a separately instrumented reducer."""

from collections import Counter
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import distributed as dist
from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import allreduce_hook

from confirmation_training.binding import bind
from cycle_four import campaign, replay
from cycle_two.replay import fixed_ddp
from decoder_layout import model as layout
from outer_clip import verify as verify_reference
from outer_clip.worker import explicit_step
from outer_ddp import visits
from outer_ddp import worker as fixture
from replay_budget import inputs as indexed, observe, row_scope
from replay_budget.audit import _machine, _Rows
from stream_c4.optimizer import gradient_digest, loss_record
from stream_update.adapter import CpuAutocast
from stream_update.state import fingerprint, state
from training import train
from window_gain import digest

from . import ARMS, CELLS, WIDTHS, require, source


def reference(recipe):
    """Native unwrapped reader, local sums then a rank-ordered explicit average."""
    net, opt = _machine(recipe.arm, "native")
    initial = train.consensus(state(net, opt, 0, False))
    params = {name: p for name, p in net.named_parameters() if p.requires_grad}
    checks = []
    for step in (1, 2):
        captured = []
        balance = {}

        def gather(parts, local):
            chunks = local.split([p.numel() for p in params.values()])
            named = {k: v.view_as(params[k]) for k, v in zip(params, chunks, strict=True)}
            captured.append(fingerprint(named))
            dist.all_gather(parts, local)
            left, right = (part.double() for part in parts)
            sizes = [torch.linalg.vector_norm(x).item() for x in (left, right)]
            require(min(sizes) > 0, "empty local contribution")
            balance.update(
                norms=sizes,
                cosine=torch.dot(left, right).item() / (sizes[0] * sizes[1]),
                gradient_bytes=local.numel() * local.element_size(),
            )

        probe = SimpleNamespace(get_rank=dist.get_rank, all_gather=gather)
        apply = bind(explicit_step, Concentrated=_Rows, WIDTHS=WIDTHS, dist=probe)
        check = apply(net, opt, recipe, step)
        require(len(captured) == 1, "missing rank-local reference")
        check["accumulated"] = train.gather(captured[0])
        check["rank_inputs"] = balance
        checks.append(check)
    bind(verify_reference, WIDTHS=WIDTHS)(checks)
    return initial, checks


class Watch:
    """Inspect the accumulated rank gradient before one Gloo all-reduce."""

    def __init__(self, net, hooked):
        self.names = {p: k for k, p in net.named_parameters() if p.requires_grad}
        self.hooked = hooked
        self.calls = []

    def begin(self, expected):
        self.calls.clear()
        self.expected = expected
        self.slot = None


def reduce_bucket(watch, bucket):
    require(
        watch.slot == 1 and not watch.calls and bucket.is_last() and bucket.index() == 0,
        "unexpected communication during accumulation",
    )
    ps = bucket.parameters()
    require(len(ps) == len(watch.names) and set(ps) == set(watch.names), "changed bucket inventory")
    raw = fingerprint({watch.names[p]: g for p, g in zip(ps, bucket.gradients(), strict=True)})
    require(raw == watch.expected, "rank gradient changed before all-reduce")
    tensor = bucket.buffer()
    require(
        tensor.dtype == torch.float32 and tensor.numel() == sum(p.numel() for p in ps),
        "bucket payload mismatch",
    )
    watch.calls.append(watch.slot)
    return allreduce_hook(None, bucket)


@contextmanager
def measured_row(ddp, width, slot, results):
    net, w = ddp.module, ddp._watch
    joint = hasattr(net, "_study")
    w.slot = slot
    seen = set()
    calls = Counter()
    segment, ce = net._segment, net._ce
    cuts = [[], []]

    def visit(*args):
        cuts[bool(seen_backward)].append(args[5])
        return segment(*args)

    def project(*args):
        calls["ce"] += 1
        return ce(*args)

    def live(p, g):
        require(
            ddp.require_backward_grad_sync == bool(slot)
            and p not in seen
            and g.shape == p.shape
            and g.dtype == torch.float32,
            "invalid leaf gradient",
        )
        if joint:
            require(
                net._lease is lease and lease.payload is not None and lease.forward_done,
                "inactive cast during backward",
            )
        seen.add(p)

    seen_backward = []
    with ExitStack() as scope:
        if joint:
            events = scope.enter_context(observe(net))

            def plan(*args):
                calls["layouts"] += 1
                return layout.layout(*args)

            scope.enter_context(patch.object(net, "_layout", plan))
        else:
            scope.enter_context(patch.object(net, "_segment", visit))
        scope.enter_context(patch.object(net, "_ce", project))
        counts = scope.enter_context(row_scope(net))
        lease = getattr(net, "_lease", None)
        for p in w.names:
            scope.callback(p.register_hook(lambda g, p=p: live(p, g)).remove)
        yield seen_backward
    require(
        seen == set(w.names)
        and len(seen_backward) == 1
        and w.calls == ([1] if w.hooked and slot else []),
        "missing gradients or unexpected all-reduce",
    )
    w.slot = None
    require(
        getattr(net, "_lease", None)
        is getattr(net, "_trace", None)
        is layout._active.get()
        is None,
        "row state escaped",
    )
    if joint:
        trace = visits(width, events, "bypass")
        require(
            lease.payload is None
            and counts.backward == counts.casts == 1
            and counts.forward + counts.replay == calls["ce"],
            "lease mismatch",
        )
        calls["casts"] = counts.casts
    else:
        trace = visits(width, cuts, "original")
    expected = list(range(0, width, 64))
    require(
        trace["offsets"] == sorted(expected + ([] if joint else [0, 128])),
        "unexpected nested segment replay",
    )
    calls["entries"] = len(expected) + len(trace["offsets"])
    require(calls["layouts"] == (calls["entries"] if joint else 0), "layout drift")
    results.append(dict(calls))


def update(ddp, opt, step, recipe, cell, check):
    net, watch = ddp.module, ddp._watch
    rank, device = dist.get_rank(), torch.device("cpu")
    width = WIDTHS[step - 1]
    cfg = SimpleNamespace(**dict(vars(recipe), stream={str(width): [64, 2]}))
    data = _Rows(step)
    for group in opt.param_groups:
        group["lr"] = recipe.lr(step, replay.TOKENS[step])
    watch.begin(check["accumulated"][rank])
    scope = ExitStack()
    outputs, counts, flags = [], [], []
    values = {}

    def inputs(bundle, start, indices, cursor, where, config):
        scope.close()
        slot = len(counts)
        require(
            slot in (0, 1)
            and indices == [rank + slot * 2]
            and bundle is data
            and start == 0
            and cursor == step
            and where == device
            and config is cfg,
            "row placement",
        )
        if slot:
            values["first"] = gradient_digest(net)
        fn = train.inputs if cell == "native" else indexed
        row, linked, seeds = fn(bundle, start, indices, cursor, where, config)
        require(
            seeds == [42 + 64 * step + indices[0]]
            and linked.tolist() == [indices[0] == data.linked],
            "corruption drift",
        )
        flags.append(scope.enter_context(measured_row(ddp, width, slot, counts)))
        return row, linked, seeds

    def combine(out, linked, batch, config, world):
        require(
            batch == train.Batch(width, 4, 3, 11)
            and world == 2
            and ddp.require_backward_grad_sync == bool(outputs),
            "changed no_sync or objective",
        )
        loss, chunk = train.combine(out, linked, batch, config, world)
        outputs.append(fingerprint({str(i): x for i, x in enumerate((*out, loss, chunk))}))
        flags[-1].append(True)
        return loss, chunk

    def backward(*args):
        with scope:
            total = bind(train.backward, torch=CpuAutocast(), inputs=inputs, combine=combine)(*args)
        require(len(counts) == len(outputs) == 2, "incomplete update")
        values["pre_clip"] = gradient_digest(net)
        return total

    stats = bind(train.update, backward=backward)(
        ddp, opt, data, 0, width, 4, step, device, cfg, train.Targets(net.cfg, None, None)
    )
    local = train.gather(dict(grad=values.pop("first"), rows=outputs))
    values.update(local=digest(local), loss=loss_record(stats), post=state(net, opt, step, True))
    require(
        values["local"] == check["local"]
        and values["pre_clip"] == check["pre_clip"]
        and values["post"] == check["post"]
        and stats["grad"] == check["norm"],
        "independent objective, gradient or optimizer mismatch",
    )
    require(not ddp._has_rebuilt_buckets and stats["packed"] is None, "unexpected DDP policy")
    return dict(
        values=train.consensus(values),
        counts=train.gather(counts),
        bucket_rows=train.gather(list(watch.calls)),
    )


def exercise(recipe, cell, hooked, checks):
    def build(mode, watching, saved=None):
        require(mode == cell and watching is hooked, "fixture mismatch")
        net, opt = _machine(recipe.arm, cell)
        if saved is not None:
            weights, groups = torch.load(saved, map_location="cpu", weights_only=True)
            net.load_state_dict(weights, strict=True)
            opt.load_state_dict(groups)
        ddp = fixed_ddp(
            net, broadcast_buffers=False, gradient_as_bucket_view=True, bucket_cap_mb=64
        )
        ddp._watch = Watch(net, hooked)
        if hooked:
            ddp.register_comm_hook(ddp._watch, reduce_bucket)
        return ddp, opt

    def apply(ddp, opt, step, cfg, watching):
        require(cfg is recipe and watching is hooked, "changed update")
        return update(ddp, opt, step, cfg, cell, checks[step - 1])

    return bind(fixture.exercise, build=build, update=apply)(cell, hooked, recipe)


def study(arm):
    recipe = campaign.Recipe(**campaign.design(arm))
    initial, checks = reference(recipe)
    paths = {}
    for cell in CELLS:
        for hooked in (False, True):
            start, results = exercise(recipe, cell, hooked, checks)
            require(start == initial, "initialization changed")
            buckets = [x.pop("bucket_rows") for x in results]
            require(
                buckets == [[[1], [1]]] * 2 if hooked else buckets == [[[], []]] * 2,
                "changed bucket activity",
            )
            if hooked:
                require(results == ordinary, "comm hook changed trajectory")
            else:
                ordinary = results
        values = [v["values"] for v in ordinary]
        if cell == "native":
            baseline = values
        require(values == baseline, "changed stock DDP numerics")
        calls = Counter()
        for record in ordinary:
            for rank in record["counts"]:
                for row in rank:
                    calls.update(row)
        paths[cell] = dict(trajectory=digest(values), calls=dict(calls), hook_rows=buckets)
    return dict(initial=digest(initial), reference=checks, paths=paths)


def rehearse():
    require(
        dist.get_backend() == "gloo"
        and dist.get_world_size() == 2
        and torch.get_num_threads() == torch.get_num_interop_threads() == 1,
        "expected two single-threaded local ranks",
    )
    return dict(
        source=source(),
        torch=str(torch.__version__),
        backend=dist.get_backend(),
        ranks=dist.get_world_size(),
        readers={arm: study(arm) for arm in ARMS},
    )


if __name__ == "__main__":
    bind(fixture.main, __file__=__file__, rehearse=rehearse)()
