"""Rank-local generated teacher extraction. All checks and digests are outside timing."""

from contextlib import ExitStack
from time import perf_counter_ns

import torch

import architecture
import model
from generated_step.rows import Generated
from stream_update.state import fingerprint
import teacher_cast
from teacher_replay import Session, _check_device

from .validate import (
    CPU, DATA, FLAGS, GPU, PATHS, TEACHER, VERSION, orders, policy, require, shape, summary, validate,
)


def _policy(d, rank):
    require(
        type(d) is torch.device and torch.get_num_threads() == 1
        and torch.get_default_dtype() == torch.float32
        and not torch.distributed.is_initialized() and torch.is_grad_enabled()
        and not torch.is_inference_mode_enabled() and not torch.is_autocast_enabled(d.type),
        "require an isolated one-thread worker in ordinary grad mode",
    )
    if d == torch.device("cpu"):
        return None
    require(
        d.type == "cuda" and d.index == rank and torch.cuda.is_initialized()
        and torch.cuda.current_device() == rank
        and torch.cuda.get_device_name(d).startswith("NVIDIA H100")
        and "MIG" not in torch.cuda.get_device_name(d).upper(),
        "select this rank's explicit full H100",
    )
    # The session guard validates the actual current flags, device and stream.
    return dict(cuda=policy(), bf16_reduction=_check_device(d))


def _rng(d):
    return [torch.get_rng_state()] + ([torch.cuda.get_rng_state(d)] if d.type == "cuda" else [])


def _section(d, call, *, timed=False):
    if d.type == "cpu":
        require(not timed)
        return call(), None
    if timed:
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        end.record()
    torch.cuda.synchronize(d)
    torch.cuda.reset_peak_memory_stats(d)
    t0 = perf_counter_ns()
    if timed:
        start.record()
    value = call()
    if timed:
        end.record()
    torch.cuda.synchronize(d)
    wall = (perf_counter_ns() - t0) / 1e6
    obs = dict(
        wall_ms=wall, peak_allocated_bytes=torch.cuda.max_memory_allocated(d),
        peak_reserved_bytes=torch.cuda.max_memory_reserved(d),
        live_allocated_bytes=torch.cuda.memory_allocated(d),
        live_reserved_bytes=torch.cuda.memory_reserved(d),
    )
    if timed:
        obs["event_ms"] = start.elapsed_time(end)
    return value, obs


def _addr(t):
    return t.untyped_storage().data_ptr()


def _pin(t, key):
    return fingerprint({key: t})


def _unique(items):
    addresses = {_addr(x) for x in items}
    require(len(addresses) == len(items) and 0 not in addresses, "storage reused or missing")
    return addresses


def _runtime(d):
    tiny = d.type == "cpu"
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(42)
        net = model.LaLaLanD(model.tiny(True) if tiny else model.pilot(True))
        require(next(net.parameters()).device.type == "cpu", "expected CPU initialization")
        net = net.float().eval().requires_grad_(False).to(d)
    if tiny:
        g = torch.Generator(device="cpu").manual_seed(42)
        rows = tuple(torch.randint(0, 96, (1, 12288), generator=g) for _ in range(2))
    else:
        source = Generated(10883)
        require(source.digest() == DATA, "wrong generated batch")
        rows = tuple(torch.from_numpy(source.get(i)[0]).reshape(1, -1).to(d) for i in (0, 8))
    return net, rows


def _private(session):
    return [session._blocks, session._offset, *session._past,
            *(w for w, _ in session._weights())] + (
        [] if session._hidden is None else [session._hidden]
    )


class _Study:
    def __init__(self, d, rank, flags, rng):
        self.d, self.rank, self.flags, self.rng = d, rank, flags, rng
        self.net, self.rows = _runtime(d)
        self.spec = shape(CPU if d.type == "cpu" else GPU)
        self.paths = dict(native=architecture.extract_teacher, cast=teacher_cast.extract_teacher)
        self.refs = ()
        c = self.net.cfg
        require(
            c.d_model == self.spec["hidden"] and c.encoder_layers == self.spec["layers"]
            and sum(p.numel() for p in self.net.parameters()) == self.spec["parameters"]
            and len(tuple(self.net.parameters())) == self.spec["tensors"],
            "unexpected generated teacher",
        )
        require(
            all(t.device == d and t.shape == (1, self.spec["width"]) and t.is_contiguous()
                and t.dtype == torch.long and not t.is_inference() for t in self.rows)
            and not torch.equal(*self.rows), "wrong generated rows",
        )
        self.witness = self._state()
        self.teacher, self.ids = self._pins()
        require(d.type == "cpu" or self.teacher == TEACHER, "wrong generated pilot teacher")
        self._check()

    def _state(self):
        return teacher_cast._witness(self.net, self.d), tuple(
            (id(t), _addr(t), t._version) for t in self.rows
        )

    def _pins(self):
        return fingerprint(self.net.state_dict()), [_pin(t, "ids") for t in self.rows]

    def _check(self):
        require(self._state() == self.witness, "changed teacher or input")
        require(_policy(self.d, self.rank) == self.flags, "changed stream or policy")
        require(all(torch.equal(x, y) for x, y in zip(self.rng, _rng(self.d), strict=True)),
                "changed RNG")

    def _extract(self, fn, order):
        outputs = []
        for i in order:
            with torch.autocast(self.d.type, dtype=torch.bfloat16, cache_enabled=False):
                outputs.append(fn(self.net, self.rows[i]))
        return outputs

    def _verify(self, outputs, order):
        self._check()
        require(
            all(type(t) is torch.Tensor and t.device == self.d
                and t.shape == (1, self.spec["width"], self.spec["hidden"])
                and t.dtype == torch.bfloat16 and t.is_contiguous() and not t.requires_grad
                and not t.is_inference() and t._base is None
                and t.untyped_storage().nbytes() == self.spec["target_bytes"] for t in outputs),
            "wrong BF16 target layout or lifetime",
        )
        if not self.refs:
            require(order == (0, 1, 0), "expected initial native A,B,A")
            self.refs = tuple(t.detach().clone() for t in outputs[:2])
            require(not torch.equal(*self.refs), "non-distinct targets")
        active = [*self.net.parameters(), *self.rows, *self.refs, *outputs]
        for name in PATHS[2:]:
            if name in self.paths:
                active.extend(_private(self.paths[name]))
        _unique(active)
        for t, i in zip(outputs, order, strict=True):
            require(torch.equal(t.view(torch.uint8), self.refs[i].view(torch.uint8)),
                    "BF16 target bytes changed")

    def _aba(self, fn):
        order = (0, 1, 0)
        outputs = self._extract(fn, order)
        self._verify(outputs, order)
        return [_pin(t, "target") for t in outputs]

    def verify(self):
        # Keep all three outputs live until checked. Discard them before the next path.
        checks = {k: self._aba(fn) for k, fn in self.paths.items()}
        require(all(r == checks["native"] for r in checks.values()), "different target pins")
        return checks

    def window(self, name, order):
        fn = self.paths[name]
        outputs, obs = _section(self.d, lambda: self._extract(fn, order), timed=True)
        self._verify(outputs, order)
        return dict(obs, calls=len(outputs), exact=len(outputs))

    def finish(self, original):
        final = self.verify()
        self._check()
        require(self._pins() == (self.teacher, self.ids), "content changed")
        pins = [_pin(t, "target") for t in self.refs]
        require(pins == original[:2], "mutated target reference")
        return final, dict(teacher=self.teacher, rows=self.ids, targets=pins,
                           source=DATA if self.d.type == "cuda" else "tiny-42")


def measure(device, rank):
    plan = orders(rank)
    d = device
    flags = _policy(d, rank)
    gpu = d.type == "cuda"
    capacity = torch.cuda.get_device_properties(d).total_memory if gpu else None
    if gpu:
        require(75 << 30 <= capacity <= 81 << 30, "expected a full H100")
    rng = _rng(d)
    setup, windows = {}, []
    study, setup["fixture"] = _section(d, lambda: _Study(d, rank, flags, rng))
    with ExitStack() as stack:
        for name in (PATHS[2:] if gpu else PATHS[2:3]):
            def create(capture=name == "captured"):
                return stack.enter_context(Session(study.net, capture=capture))

            session, setup[name] = _section(d, create)
            study.paths[name] = session
            study._check()
        initial, setup["initial"] = _section(d, study.verify)
        if gpu:
            for i, order in enumerate(plan):
                pair = [i % 2, 1 - i % 2]
                paths = {k: study.window(k, pair) for k in order}
                windows.append(dict(order=order, rows=pair, paths=paths))
        (final, identity), setup["final"] = _section(d, lambda: study.finish(initial["native"]))
        sessions = {k: study.paths[k] for k in PATHS[2:] if k in study.paths}
        counts = {k: s.counts() for k, s in sessions.items()}
        _, setup["close"] = _section(d, stack.close)
        require(all(s._closed and s._graph is None and s._view is None and s._past is None
                    for s in sessions.values()), "session cleanup failed")
    study._check()
    record = dict(
        version=VERSION, rank=rank, mode=GPU if gpu else CPU, seed=42,
        precision="frozen_fp32_uncached_bf16", policy=flags, capacity=capacity,
        shape=study.spec, identity=identity,
        checks=dict.fromkeys(FLAGS, True) | dict(initial=initial, final=final),
        setup=setup if gpu else None, windows=windows, counts=counts,
        summary=summary(windows) if gpu else None,
    )
    return validate(record, rank)
