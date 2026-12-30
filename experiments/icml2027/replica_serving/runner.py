"""Supplementary replica diagnostic for already approved models and pre-staged inputs.

No checkpoint loader, scheduler or case reader. The caller owns authorization and
model provenance. This path cannot yield a primary serving or confirmation result.
"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
from dataclasses import asdict
from hashlib import sha256
import math
import resource
import sys
import time

import torch

from architecture.network import Model
from controls import Control, meter
from evaluation import inference, serving
from evaluation.long_context import digest, is_hash
from resident_cache.storage import require

from .layout import FAMILIES, NEW_IDS, SPANS, collect, order, payload
from .reader import Reader

VERSION = "supplementary-replicas-v1"


def identity(model):
    """Hash config, parameters and all buffers out of band, one tensor at a time."""
    require(
        type(model) in (Model, Control)
        and all(
            not (m.training or m._forward_hooks or m._forward_pre_hooks) for m in model.modules()
        ),
        "expected unmodified evaluation replica",
    )
    device = model.bos.device
    stamps = {}
    for name, item in (*model.named_parameters(), *model.named_buffers()):
        require(
            item.device == device
            and not torch.is_inference(item)
            and (not item.is_floating_point() or item.dtype == torch.float32),
            "expected one device and FP32 master weights",
        )
        raw = item.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
        stamps[name] = [str(item.dtype), list(item.shape), sha256(raw).hexdigest()]
        del raw
    return digest([type(model).__name__, asdict(model.cfg), stamps])


class _Rank:
    """One persistent worker per device. No request state crosses rank boundaries."""

    def __init__(self, model, part, ids):
        self.device = model.bos.device
        self.part = part
        self.ids = ids.to(self.device)
        inference._check_ids(model, self.ids)
        self.span = self.ids.size(1)
        self.impl = (
            Reader(model, self.span)
            if type(model) is Control and model.cfg.family in FAMILIES
            else model
        )
        self.ctx = None
        self._fence()

    def _fence(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _generate(self, model, ctx):
        def observe():
            self._fence()
            first.append(time.perf_counter())

        first = []
        answers, ended, slots = inference.generate(model, ctx, NEW_IDS, first_block=observe)
        require(
            len(first) == 1 and not any(ended) and slots == len(self.ids) * NEW_IDS,
            "early stop or invalid first return",
        )
        return (self.part, answers), first[0]

    @torch.inference_mode()
    def step(self, action):
        place = torch.cuda.device(self.device) if self.device.type == "cuda" else nullcontext()
        with place, torch.autocast(self.device.type, dtype=torch.bfloat16, cache_enabled=False):
            result = self._step(action)
            self._fence()
            return result

    def _step(self, action):
        require((self.ctx is not None) == (action == "decode"), "unpaired replica phase")
        if action == "full":
            state = inference._commit(self.impl, self.ids, None, self.part.seeds)
            del state
        elif action == "prompt":
            self.ctx = inference.prefill(self.impl, self.ids[:, :-NEW_IDS], self.part.seeds)
        elif action == "decode":
            context, self.ctx = self.ctx, None
            return self._generate(self.impl, context)
        elif action == "meter":
            log = {}
            wrapper = meter.instrument(self.impl, log)
            ctx = inference.prefill(wrapper, self.ids[:, :-NEW_IDS], self.part.seeds)
            out, _ = self._generate(wrapper, ctx)
            require(
                log and all(math.isfinite(v) and v >= 0 for v in log.values()), "invalid counters"
            )
            if isinstance(self.impl, Reader):
                size = payload(self.impl.cfg, local_batch=len(self.ids), span=self.span)
                place = "device" if self.device.type == "cuda" else "host"
                require(
                    log["committed_tokens"] == self.ids.numel()
                    and log["kv_" + place + "_bytes"] >= size,
                    "unreported K/V capacity",
                )
            return out, log
        else:
            raise ValueError("unknown replica phase")


def _trial(fanout, counters, *, batch, seed, vocab, clock=time.perf_counter):
    """Wait for all ranks at each fence. Staging and grading are outside these intervals."""
    require(len(counters) == len(order(batch, seed)), "missing energy reader")
    begin = clock()
    fanout("full")
    prefilled = clock()
    before = [f() if f else None for f in counters]
    start = clock()
    fanout("prompt")
    fence = clock()
    responses = fanout("decode")
    done = clock()
    after = [f() if f else None for f in counters]
    require(begin < prefilled <= start < fence < done, "nonmonotone replica clock")
    outputs = collect([o for o, _ in responses], batch=batch, seed=seed, vocab=vocab)
    stamps = {o[0].rank: t for o, t in responses}
    require(all(fence < t <= done for t in stamps.values()), "invalid replica first return")
    joules = [
        (
            b - a
            if a is not None
            and b is not None
            and math.isfinite(a)
            and math.isfinite(b)
            and 0 <= a < b
            else None
        )
        for a, b in zip(before, after, strict=True)
    ]
    return outputs, dict(
        full_seconds=prefilled - begin,
        prompt_seconds=fence - start,
        request_seconds=done - start,
        first_seconds=[stamps[r] - start for r in range(len(counters))],
        joules=joules,
    )


def _hardware(models, partitions):
    require(len(models) == len(partitions), "wrong replica count")
    devices = [m.bos.device for m in models]
    require(
        all(d.type == "cuda" for d in devices) and len(set(devices)) == len(devices),
        "distinct accelerator per replica required",
    )
    props = [torch.cuda.get_device_properties(d) for d in devices]
    names = {p.name for p in props}
    uuids = tuple(str(p.uuid) for p in props)
    require(
        len(names) == 1
        and "H100" in next(iter(names))
        and len(set(uuids)) == len(models)
        and all(u.strip() and u != "None" for u in uuids),
        "unmatched or unknown hardware",
    )
    return devices, uuids, next(iter(names))


def _pools(stack, models, parts, full):
    workers = []
    for m, p in zip(models, parts, strict=True):
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=1))
        local = full[list(p.rows)]
        rank = pool.submit(_Rank, m, p, local).result()
        workers.append((pool, rank))

    def run(phase):
        tasks = [pool.submit(rank.step, phase) for pool, rank in workers]
        return [task.result() for task in tasks]

    return run


def measure(models, full, *, checkpoint, seed=42, references=None):
    """One opt-in H100 diagnostic cell. Retain the returned record privately."""
    from .account import summarize

    require(
        type(full) is torch.Tensor
        and full.ndim == 2
        and full.is_cpu
        and full.dtype == torch.long
        and full.size(1) in SPANS
        and is_hash(checkpoint),
        "unregistered cell",
    )
    batch, span = full.shape
    parts = order(batch, seed)
    devices, uuids, name = _hardware(models, parts)
    weights = {identity(m) for m in models}
    require(len(weights) == 1 and span <= models[0].cfg.max_seq, "different replicas or capacity")
    vocab = models[0].cfg.text_vocab
    samples, answers = [], None
    with ExitStack() as stack:
        fanout = _pools(stack, models, parts, full)
        counters = [stack.enter_context(serving._energy(d)) for d in devices]
        for run in range(6):
            if run == 1:
                for d in devices:
                    torch.cuda.reset_peak_memory_stats(d)
            result, times = _trial(fanout, counters, batch=batch, seed=seed, vocab=vocab)
            if run == 0:
                answers = result
            else:
                require(result == answers, "nondeterministic output")
                samples.append(times)
        peaks = [
            dict(
                allocated=torch.cuda.max_memory_allocated(d),
                reserved=torch.cuda.max_memory_reserved(d),
            )
            for d in devices
        ]
        replay = fanout("meter")
        require(
            collect([o for o, _ in replay], batch=batch, seed=seed, vocab=vocab) == answers,
            "meter changed answers",
        )
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
        1 if sys.platform == "darwin" else 1024
    )
    require({identity(m) for m in models} == weights, "replica changed during measurement")
    correct = target = None
    if references is not None:
        require(
            type(references) is torch.Tensor
            and references.ndim == 2
            and references.is_cpu
            and references.dtype == torch.long
            and len(references) == batch
            and 0 < references.size(1) <= NEW_IDS
            and ((references >= 0) & (references < vocab)).all().item(),
            "invalid references",
        )
        target = serving._tensor_identity(references)
        correct = sum(
            row[: len(ref)] == ref for row, ref in zip(answers, references.tolist(), strict=True)
        )
    return dict(
        version=VERSION,
        primary_eligible=False,
        checkpoint=checkpoint,
        weights=weights.pop(),
        devices=list(uuids),
        device_name=name,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        precision="bf16",
        batch=batch,
        span=span,
        seed=seed,
        warmups=1,
        repeats=5,
        output_tokens=NEW_IDS,
        full_sha256=serving._tensor_identity(full),
        reference_sha256=target,
        output_sha256=digest(answers),
        samples=samples,
        summary=summarize(samples, batch=batch, devices=uuids, correct=correct),
        peaks=peaks,
        process_peak_rss_bytes=peak_rss,
        meter=[m for _, m in replay],
    )
