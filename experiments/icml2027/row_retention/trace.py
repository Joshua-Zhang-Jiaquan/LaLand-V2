"""Full streamed-row accounting using the existing CPU FakeTensor trace."""

import torch
from torch._subclasses.fake_tensor import FakeTensorMode, FakeTensor

from architecture import preset
from data import check
from selective_replay import meta
from selective_replay.policy import Policy

from .carry import Inspection

SCHEDULES = ("native", "cast", "head", "both")
DECODERS = ("diffusion", "ar")
COUNTS = (1, 4, 16)


def sample(decoder, schedule, segments, *, size="1b"):
    check(
        type(segments) is int
        and segments in COUNTS
        and type(schedule) is str
        and schedule in SCHEDULES
        and type(decoder) is str
        and decoder in DECODERS
        and type(size) is str
        and size in ("tiny", "1b"),
        "unexpected setting",
    )
    segment, tile = (64, 13) if size == "tiny" else (4096, 256)
    n = segment * segments
    active = segment if decoder == "ar" else segment // 2
    projected = [min(tile, active - i) for i in range(0, active, tile)]
    cfg = preset(
        size,
        decoder=decoder,
        hierarchy=decoder == "diffusion",
        ce_chunk=tile,
        retrieval="lexical",
        supervision="none",
        copy_dim=64,
        refinement="deterministic",
        rounds=2,
    )
    witness = Inspection(cfg, segment, segments)

    class Base(meta._Native):
        prepare = witness.prepare

    class Treatment(meta._Treatment, Base):
        """Keep the original head and bind the inspected lookup just below Policy."""

    check(
        Treatment.__mro__[1:5] == (meta._Treatment, Policy, Base, meta._Native)
        and Treatment.prepare is Policy.prepare
        and Base.prepare is witness.prepare,
        "changed checkpoint or carry method order",
    )

    with torch.random.fork_rng(devices=[]), FakeTensorMode(allow_fallback_kernels=False):
        model = Base(cfg) if schedule == "native" else Treatment(cfg)
        model.schedule = schedule
        trace = meta._Trace(model, segment, active)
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
                out = model(
                    ids, mask, times, weights, segment=segment, group=16, ck=True, policy=None
                )
                loss = sum(v.sum() for v in out)
            trace.measure("after_forward")
            peak, operator, mm, casts = trace.high, trace.kind, trace.mm, trace.casts
            visits = len(trace.tiles)
            check(
                trace.tiles == projected * segments and trace.nonzeros == segments,
                "missing initial projection",
            )
            witness.finish_forward()
            loss.backward()
        carry = witness.report()
        check(
            not trace.fused and trace.mm > mm and trace.nonzeros == 2 * segments,
            "unexpected attention or replay",
        )
        parameters = list(model.parameters())
        check(
            all(
                (p.grad is not None) == p.requires_grad
                and (
                    p.grad is None
                    or (
                        isinstance(p.grad, FakeTensor)
                        and p.grad.dtype == torch.float32
                        and p.grad.shape == p.shape
                    )
                )
                for p in parameters
            ),
            "missing gradient coverage",
        )
        check(
            (casts, trace.casts)
            == ((visits, len(trace.tiles)) if schedule == "native" else (1, 1)),
            "wrong conversion coverage",
        )
        check(
            sorted(trace.tiles[visits:])
            == sorted(projected * segments * (1 if schedule in ("head", "both") else 2)),
            "wrong replayed projection grid",
        )
        result = dict(
            decoder=decoder,
            schedule=schedule,
            size=size,
            positions=n,
            segments=segments,
            segment=segment,
            group=16,
            outer_checkpoint=False,
            synthetic=True,
            stream_ce=tile,
            parameters=trace.params,
            trainable_parameters=trace.trainable,
            active_targets=active * segments,
            gradient_bucket_and_moments_bytes=trace.persistent,
            gradient_elements=sum(p.numel() for p in parameters if p.grad is not None),
            initial_bytes=initial,
            forward_matrix_flops=mm,
            backward_matrix_flops=trace.mm - mm,
            matrix_flops=trace.mm,
            forward_peak_bytes=peak,
            forward_peak_operator=operator,
            sampled_peak_bytes=trace.high,
            sampled_peak_operator=trace.kind,
            forward_casts=casts,
            replay_casts=trace.casts - casts,
            forward_tiles=visits,
            replay_tiles=len(trace.tiles) - visits,
            dispatch_events=trace.events,
            storage_samples=trace.samples,
            nonzero_calls=trace.nonzeros,
            carry=carry,
            substitutions=[
                "active CE nonzero count",
                "lexical alignment and ID range truth values",
            ],
        )
        return result
