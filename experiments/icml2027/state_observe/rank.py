"""Capture from both actual row calls, then hash and assemble outside the measured update."""

from contextlib import contextmanager, nullcontext
from copy import deepcopy

import torch

import state_measure as m
from vocab_qualify.protocol import check
from .commitments import _hash, fingerprints


def _counters(counts, before, after):
    seen = {}
    for name in ("backward", "empty", "empty_replay"):
        a, b = before.get(name, 0), after.get(name, 0)
        check(type(a) is type(b) is int and 0 <= a <= b, "invalid derivative counters")
        seen[name] = b - a
    return dict(
        casts=counts.casts,
        backward=counts.backward,
        forward=counts.forward,
        replay=counts.replay,
        projections=counts.projections,
        derivatives=seen["backward"],
        empty=seen["empty"],
        empty_replay=seen["empty_replay"],
    )


def _observe(rows, linked, indexed, n, arm, seed):
    ids, mask, t, tail = rows
    check(
        isinstance(linked, torch.Tensor) and linked.dtype == torch.bool and linked.shape == (1,),
        "invalid linked flag",
    )
    extra = ()
    if indexed:
        from state_joint import _Plan
        from state_scale import _Bound

        check(type(tail) is _Plan and type(tail.row) is _Bound, "candidate missing target plan")
        row = tail.row
        check(
            row.arm == arm
            and row.segment == 4096
            and row.seeds == (seed,)
            and all(
                x is original and x._version == version
                for x, (original, version) in zip(rows[:3], tail.originals, strict=True)
            )
            and (row.weight._version, row.index._version) == row.versions,
            "wrong or stale plan",
        )
        weight = row.weight
        extra = (row.index,)
    else:
        weight = tail
    tensors = (ids, mask, t, weight, linked, *extra)
    check(
        all(
            isinstance(x, torch.Tensor) and x.device == ids.device and not x.requires_grad
            for x in tensors
        ),
        "mixed or differentiable inputs",
    )
    check(
        ids.shape == (1, n)
        and ids.dtype == t.dtype == torch.int64
        and t.shape == (1, n // 32)
        and mask.shape == weight.shape == (1, n // 32, 32)
        and mask.dtype == torch.bool
        and weight.dtype == torch.float32,
        "unexpected AR tensors",
    )
    return tensors, tuple(x._version for x in tensors), row.bounds if indexed else None


def _inspect(observation, n):
    tensors, versions, bounds = observation
    check(versions == tuple(x._version for x in tensors), "input mutated after capture")
    ids, mask, t, weight, linked, *index = (x.detach().cpu() for x in tensors)
    check(
        ids.min() >= 0
        and ids.max() < 248070
        and not mask.any()
        and (t == 1).all()
        and ((weight == 0) | (weight == 1)).all(),
        "invalid AR inputs",
    )
    offsets = torch.nonzero(weight.flatten(), as_tuple=True)[0]
    targets = offsets.numel()
    labels = targets if linked.item() else 0
    check(
        (16 <= targets <= 352 and offsets[0] >= n - 2048) if linked.item() else targets == n,
        "invalid target mask",
    )
    if index:
        check(index[0].dtype == torch.long, "wrong selector dtype")
        planned = offsets % 4096 if labels else torch.arange(4096, device="cpu")
        expected_bounds = (0,) * (n // 4096) + (targets,) if labels else ()
        check(
            type(bounds) is tuple
            and all(type(x) is int for x in bounds)
            and bounds == expected_bounds
            and torch.equal(index[0], planned),
            "different target offsets",
        )
    return [_hash(ids, mask, t, weight, offsets), labels]


class RankUpdate:
    """One rank in one event. Allocate before the barrier. Release after finish."""

    def __init__(self, plan, *, identity, mode, index, rank, address):
        spec = m._plan(plan)
        check(
            m._same(identity, plan["identity"])
            and mode in m.MODES
            and type(index) is int
            and 0 <= index < len(m.EVENTS),
            "invalid observed identity",
        )
        self.members = address.members(rank)
        self.kind, self.offset = m.EVENTS[index]
        check(
            address.width == spec["width"] and address.step == spec["start"] + self.offset,
            "event or width mismatch",
        )
        self.live = plan["kind"] == "worker"
        self.pin, self.device, self.arm = m.digest(plan), identity["devices"][rank], spec["arm"]
        self.rank, self.mode, self.index, self.at = rank, mode, index, address
        if self.live:
            from vocab_qualify.runner import device_record

            dist = torch.distributed
            check(
                dist.is_initialized()
                and dist.get_world_size() == m.WORLD
                and dist.get_rank() == rank
                and torch.cuda.is_initialized()
                and torch.cuda.current_device() == rank
                and torch.cuda.current_stream(rank) == torch.cuda.default_stream(rank)
                and torch.cuda.is_bf16_supported(including_emulation=False)
                and m._same(self.device, device_record(rank)),
                "wrong running rank or device",
            )
        self.scope = None
        if mode == "state_device":
            from state_device import row_scope

            self.scope = row_scope
        self.rows = []
        self.net = None
        self.closed = self.pending = False

    @contextmanager
    def row(self, net, members, rows, linked, seeds, teacher):
        """Enter inside the actual DDP sync context, around forward and complete backward."""
        check(
            not self.closed and not self.pending and len(self.rows) < 2, "overlapping or extra rows"
        )
        self.pending = True
        i = len(self.rows)
        member = self.members[i]
        sync = net.require_backward_grad_sync
        seed = 42 + 64 * self.at.step + member
        n = self.at.width
        check(
            type(members) is type(seeds) is list
            and len(members) == len(seeds) == 1
            and type(members[0]) is type(seeds[0]) is int
            and members == [member]
            and seeds == [seed]
            and sync is bool(i)
            and not getattr(net, "_has_rebuilt_buckets", False),
            "wrong row order, seed or gradient synchronization",
        )
        if self.net is None:
            if self.live:
                check(
                    isinstance(net, torch.nn.parallel.DistributedDataParallel)
                    and net.gradient_as_bucket_view
                    and net.find_unused_parameters
                    and not net.broadcast_buffers
                    and not net.static_graph
                    and net.bucket_bytes_cap == 64 * 2**20,
                    "changed DDP configuration",
                )
            self.net = net
        check(
            net is self.net
            and net.module.training
            and (self.scope is not None) == hasattr(net.module, "_candidate"),
            "different training instance or treatment",
        )
        d = rows[0].device
        check(
            d == (torch.device("cuda", self.rank) if self.live else torch.device("cpu"))
            and isinstance(teacher, torch.Tensor)
            and teacher.device == d
            and not teacher.requires_grad
            and teacher.dtype in (torch.bfloat16, torch.float32)
            and teacher.shape == (1, n, 640),
            "incorrect device or frozen targets",
        )
        data = _observe(rows, linked, bool(self.scope), n, self.arm, seed)
        before = net.module.witness.copy() if self.scope else None
        with self.scope(net.module) if self.scope else nullcontext() as counts:
            yield
        check(
            net.require_backward_grad_sync is sync
            and not getattr(net, "_has_rebuilt_buckets", False),
            "changed reduction policy during backward",
        )
        witness = _counters(counts, before, net.module.witness) if self.scope else None
        self.rows.append((data, members[0], seeds[0], sync, teacher.shape[1], witness))
        self.pending = False

    def finish(self, opt, metrics, *, seconds, memory):
        """Supply synchronized native update fields and this rank's separate local clock."""
        check(
            not self.closed and not self.pending and len(self.rows) == 2, "missing or reused update"
        )
        self.closed = True
        rows, self.rows = self.rows, []
        n = self.at.width
        actual = [_inspect(row[0], n) for row in rows]
        key, labels = self.at.pair(self.rank, actual)
        counters = {} if self.scope else None
        work = dict(
            members=[],
            seeds=[],
            sync=[],
            teacher_positions=0,
            ce_targets=0,
            nonempty_tiles=0,
            empty_tiles=0,
        )
        for (_, member, seed, sync, teacher_positions, observed), labels_here in zip(
            rows, labels, strict=True
        ):
            work["members"].append(member)
            work["seeds"].append(seed)
            work["sync"].append(sync)
            work["teacher_positions"] += teacher_positions
            targets = labels_here or n
            active = (targets + 255) // 256
            empty = n // 4096 - 1 if labels_here else 0
            work["ce_targets"] += targets
            work["nonempty_tiles"] += active
            work["empty_tiles"] += empty
            if observed is not None:
                check(
                    m._same(
                        observed,
                        dict(
                            casts=1,
                            backward=1,
                            forward=active + empty,
                            replay=active + empty,
                            projections=2 * targets,
                            derivatives=active,
                            empty=empty,
                            empty_replay=empty,
                        ),
                    ),
                    "candidate counters do not match this row",
                )
                for name, count in observed.items():
                    counters[name] = counters.get(name, 0) + count
        step, tokens, packet, begin = self.at.fields()
        check(all(g["lr"] == metrics["lr"] for g in opt.param_groups), "unobserved learning rate")
        boundary = self.offset in (1, 2, 120)
        model = self.net.module
        self.net = None
        if self.live and boundary:
            from state_loop.model import preset

            check(
                model.cfg == preset(self.arm)
                and all(
                    g["fused"] is True and tuple(g["betas"]) == (0.9, 0.95)
                    for g in opt.param_groups
                )
                and [g["weight_decay"] for g in opt.param_groups] == [0.0, 0.1],
                "changed student or optimizer",
            )
            check(
                sum(p.numel() for p in model.parameters()) == m.PARAMS
                and sum(p.numel() for p in model.parameters() if p.requires_grad) == m.TRAINABLE,
                "unregistered student inventory",
            )
        full, sample = fingerprints(model, opt, step, gradients=True) if boundary else (None, None)
        worker = dict(
            rank=self.rank,
            uuid=self.device["uuid"],
            seconds=seconds,
            memory=memory,
            labels=labels,
            inputs=key,
            work=work,
            candidate=counters,
            sample=sample,
        )
        m._rank(worker, self.rank, self.device, step, n, self.mode, boundary)
        fields = ("width", "batch", "packed", "lr", "answer_count", "seconds", "throughput")
        common = dict(
            kind=self.kind,
            step=step,
            tokens=tokens,
            packet=packet,
            begin=begin,
            scores={k: metrics[k] for k in m.SCALARS},
            state=full,
            **{k: metrics[k] for k in fields},
        )
        return dict(plan=self.pin, mode=self.mode, index=self.index, worker=worker, common=common)


def assemble(plan, mode, index, parts, *, expected, elapsed_ns):
    """Check one rank-ordered all-gather against independently witnessed two-row digests."""
    m._plan(plan)
    check(
        mode in m.MODES
        and type(index) is int
        and 0 <= index < len(m.EVENTS)
        and type(parts) is list
        and len(parts) == m.WORLD
        and type(expected) is list
        and len(expected) == m.WORLD
        and type(elapsed_ns) is int
        and 0 < elapsed_ns < 2**63,
        "incomplete event",
    )
    for part in parts:
        m._fields(part, "plan mode index worker common")
        m._fields(part["worker"], "rank uuid seconds memory labels inputs work candidate sample")
    shared = parts[0]["common"]
    sample = parts[0]["worker"]["sample"]
    pin = m.digest(plan)
    workers = []
    for i, part in enumerate(parts):
        w = part["worker"]
        check(
            part["plan"] == pin
            and part["mode"] == mode
            and type(part["index"]) is int
            and part["index"] == index
            and m._same(part["common"], shared)
            and w["sample"] == sample
            and m._same([w["inputs"], w["labels"]], expected[i]),
            "rank disagreement or changed inputs",
        )
        workers.append(w)
    check(not {"workers", "elapsed_ns"}.intersection(shared), "unexpected rank-local metadata")
    event = dict(shared, workers=workers, elapsed_ns=elapsed_ns)
    m._event(event, *m.EVENTS[index], plan["identity"], mode)
    check(elapsed_ns + 1 >= event["seconds"] * 1e9, "invalid elapsed clock")
    return deepcopy(event)
