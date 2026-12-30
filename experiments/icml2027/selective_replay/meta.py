"""CPU FakeTensor work and sampled storage for one fresh streamed segment."""

from types import SimpleNamespace

import torch
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
from torch.multiprocessing.reductions import StorageWeakRef

from architecture import Model, lexical, preset
from confirmation_training.binding import bind
from costing.probe import Payload

from .policy import Policy, SCHEDULES


def _fake(x, dtype, shape):
    return (
        isinstance(x, FakeTensor)
        and x.device.type == "cpu"
        and x.dtype == dtype
        and x.shape == shape
    )


def _predicate(condition, message):
    # Evaluate the native comparison and reduction. Only its truth value is unavailable.
    if not _fake(condition, torch.bool, ()) or message not in (
        "lexical queries must be aligned to the segment start",
        "lexical index requires clean 18-bit text IDs",
    ):
        raise ValueError("unexpected lexical metadata predicate")


_lookup = bind(lexical.lookup.__wrapped__, _require=_predicate)


@torch.no_grad()
def _fresh(new, pos, offset, prior, ids, batch, *, skip, diagnostics, text_vocab):
    blocks = {96: 2, 248070: 128}.get(text_vocab)
    if not (
        blocks
        and batch == 1
        and offset == 0
        and prior is None
        and not skip
        and diagnostics is None
        and _fake(new, torch.int32, (1, 2 * blocks, 16))
        and _fake(pos, torch.long, (blocks,))
    ):
        raise ValueError("expected generated pages from one fresh segment")
    # Preserve native postings, chronological sort, rerank and ID gathers.
    ranked, index = _lookup(new, pos, offset, prior, ids, batch, text_vocab=text_vocab)
    if not (
        _fake(ranked, torch.long, (1, blocks, 62)) and _fake(index, torch.int32, (1, 2**19, 3))
    ):
        raise ValueError("unexpected lexical metadata result")
    return ranked, index


class _Native(Model):
    """Keep the original forward and head with only the lexical predicates bound privately."""

    prepare = bind(Model.prepare, lexical=SimpleNamespace(lookup=_fresh))


class _Treatment(Policy, _Native):
    _payload = None

    def _ce(self, h, y, cache=None):
        if (
            cache is not None
            or not torch.is_autocast_enabled("cpu")
            or torch.is_autocast_cache_enabled()
        ):
            raise ValueError("expected streamed CE with caching disabled")
        # Fresh differentiable slice per visit, including every replay. Model._ce
        # applies vocabulary.view to give each visit its own FP32 gradient edge.
        source = self.table.weight[: self.cfg.text_vocab]
        if self._payload is None:
            self._payload = source.detach().to(torch.bfloat16)
        return super()._ce(h, y, (source, self._payload))


class _Trace(Payload):
    """Add head witnesses without retaining any tensors or altering sampling times."""

    def __init__(self, model, positions, active):
        self.samples = 0
        super().__init__(model, positions, active)
        self.width = model.cfg.embed_width
        self.vocab = model.cfg.text_vocab
        self.table = StorageWeakRef(model.table.weight.untyped_storage())
        self.tiles = []
        self.casts = 0
        self.nonzeros = 0

    def measure(self, tag):
        self.samples += 1
        return super().measure(tag)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is torch.ops.aten.nonzero.default:
            if not _fake(args[0], torch.float32, (self.positions,)):
                raise ValueError("unexpected active-position selector")
            self.nonzeros += 1
        if (
            func is torch.ops.aten._to_copy.default
            and (kwargs or {}).get("dtype") == torch.bfloat16
        ):
            x = args[0]
            if _fake(x, torch.float32, (self.vocab, self.width)) and (
                StorageWeakRef(x.untyped_storage()) == self.table
            ):
                self.casts += 1
        if func._schema.name in ("aten::mm", "aten::addmm"):
            x, w = args[-2:]
            if w.shape == (self.width, self.vocab):
                if (
                    not _fake(x, torch.bfloat16, (x.size(0), self.width))
                    or w.dtype != torch.bfloat16
                ):
                    raise ValueError("expected BF16 vocabulary projection")
                self.tiles.append(int(x.size(0)))
        return super().__torch_dispatch__(func, types, args, kwargs)


def sample(decoder, schedule, *, size="1b"):
    """Trace one ungrouped checkpointed segment, excluding earlier prefix and communication."""
    if (
        any(type(name) is not str for name in (decoder, schedule, size))
        or decoder not in ("diffusion", "ar")
        or schedule not in SCHEDULES
        or size not in ("tiny", "1b")
    ):
        raise ValueError("unknown decoder, schedule or size")
    n, chunk = (64, 13) if size == "tiny" else (4096, 256)
    active = n if decoder == "ar" else n // 2
    tiles = [min(chunk, active - start) for start in range(0, active, chunk)]
    cfg = preset(
        size,
        decoder=decoder,
        hierarchy=decoder == "diffusion",
        ce_chunk=chunk,
        retrieval="lexical",
        supervision="none",
        copy_dim=64,
        refinement="deterministic",
        rounds=2,
    )
    with torch.random.fork_rng(devices=[]), FakeTensorMode(allow_fallback_kernels=False):
        model = _Native(cfg) if schedule == "native" else _Treatment(cfg)
        model.schedule = schedule
        trace = _Trace(model, n, active)
        initial = trace.high
        ids = torch.zeros(1, n, dtype=torch.long)
        mask = torch.zeros(1, n // 32, 32, dtype=torch.bool)
        times = torch.ones(1, n // 32, dtype=torch.long)
        if decoder == "diffusion":
            mask[:, :, ::2] = True
            times.fill_(2)
            weights = mask.float() * 2
        else:
            weights = torch.ones_like(mask, dtype=torch.float32)
        with trace:
            with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
                result = model(ids, mask, times, weights, segment=n, group=16, ck=True, policy=None)
                loss = sum(value.sum() for value in result)
            trace.measure("after_forward")
            forward_peak, forward_mm, forward_casts = trace.high, trace.mm, trace.casts
            forward_operator = trace.kind
            if trace.tiles != tiles or trace.nonzeros != 1:
                raise RuntimeError("incomplete forward vocabulary coverage")
            loss.backward()
        if trace.fused or trace.mm <= forward_mm or trace.nonzeros < 2:
            raise RuntimeError("missing streamed replay or unexpected attention proxy")
        if any(p.grad is None for p in model.parameters() if p.requires_grad):
            raise RuntimeError("incomplete gradient coverage")
        if schedule != "native" and (forward_casts != 1 or trace.casts != 1):
            raise RuntimeError("expected one shared BF16 vocabulary cast")
        if schedule == "native" and forward_casts != len(tiles):
            raise RuntimeError("expected a separate BF16 cast per native projection")
        layers = cfg.encoder_layers + cfg.denoiser_layers
        return dict(
            decoder=decoder,
            schedule=schedule,
            size=size,
            synthetic=True,
            positions=n,
            segment=n,
            group=16,
            outer_checkpoint=False,
            active_targets=active,
            stream_ce=chunk,
            chunks=len(tiles),
            planned_retained_chunks=(
                len(tiles)
                if schedule in ("head", "both")
                else (min(2, len(tiles)) if schedule in ("ce2", "local") else 0)
            ),
            planned_retained_layers=(
                layers
                if schedule in ("body", "both")
                else (1 if schedule in ("layer1", "local") else 0)
            ),
            forward_projection_tiles=trace.tiles[: len(tiles)],
            replay_projection_tiles=trace.tiles[len(tiles) :],
            forward_casts=forward_casts,
            replay_casts=trace.casts - forward_casts,
            parameters=trace.params,
            trainable_parameters=trace.trainable,
            gradient_bucket_and_moments_bytes=trace.persistent,
            initial_bytes=initial,
            forward_matrix_flops=forward_mm,
            backward_matrix_flops=trace.mm - forward_mm,
            matrix_flops=trace.mm,
            forward_peak_bytes=forward_peak,
            forward_peak_operator=forward_operator,
            sampled_peak_bytes=trace.high,
            sampled_peak_operator=trace.kind,
            dispatch_events=trace.events,
            storage_samples=trace.samples,
            nonzero_calls=trace.nonzeros,
            substitutions=[
                "active CE nonzero count",
                "lexical alignment and ID range truth values",
            ],
        )
