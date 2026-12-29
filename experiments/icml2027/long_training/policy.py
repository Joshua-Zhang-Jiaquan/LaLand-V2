"""Graph retention on exactly one 65,536-position row per DDP microbatch."""

from dataclasses import dataclass
from contextlib import contextmanager
from unittest.mock import patch

import torch

from architecture.network import Model, stream_checkpoint
from data import check

WIDTH = 65536


@dataclass(frozen=True)
class Schedule:
    mode: str
    segment: int
    chunk: int
    keep: int = 0
    limit_gib: int = 0
    group: int = 0


def schedule(recipe, policy):
    check(recipe.model in ("research", "controls") and type(policy) is dict, "unsupported policy")
    stream = recipe.stream.get(str(WIDTH))
    large = recipe.architecture.get("size") == "1b"
    if policy == {"mode": "stream"}:
        segment, group = stream or (4096, 16)
        check(
            segment in (2048, 4096) and 1 <= group <= 16, "stream outside qualification envelope"
        )
        return Schedule("stream", segment, 0, group=group)
    check(
        recipe.model == "research" and stream is None,
        "use the original control stream or one research policy",
    )
    chunk = policy.get("chunk")
    check(type(chunk) is int and chunk in (256, 512, 1024), "invalid CE chunk")
    mode = policy.get("mode")
    if mode == "whole":
        check(set(policy) == {"mode", "chunk", "keep", "limit_gib"}, "invalid whole-row fields")
        keep, limit = policy["keep"], policy["limit_gib"]
        check(
            type(keep) is int
            and 0 <= keep <= (1 if large else 12)
            and type(limit) is int
            and 0 <= limit <= (60 if large else 64),
            "whole-row retention too high",
        )
        return Schedule(mode, WIDTH, chunk, keep, limit)
    size = policy.get("segment")
    check(
        mode == "segment"
        and set(policy) == {"mode", "chunk", "segment"}
        and type(size) is int
        and size in (2048, 4096, 8192, 16384)
        and (not large or size <= 4096),
        "invalid segment",
    )
    if recipe.architecture.get("decoder") == "ar":
        # Every position can be a target. During replay the complete segment's
        # CE graph is live, even when its individual projections are chunked.
        check(size <= (2048 if large else 8192), "AR segment CE envelope")
    return Schedule(mode, size, chunk)


def build(recipe, plan):
    if plan.mode == "stream":
        model = recipe.build()
    else:
        from architecture import preset

        cfg = preset(**{"size": "200m", **recipe.architecture})
        model = ScheduledModel(cfg, {WIDTH: plan}).float()
    if recipe.teacher_sha256 is not None:
        # The repeatable projection is initially generated on CPU. It is a
        # nonpersistent buffer and loading the parent cannot relocate it.
        device = model.refiner.project.weight.device
        model.refiner.to(device=device)
        check(model.refiner.target_basis.device == device, "teacher basis placement")
    return model


@contextmanager
def trace_factory(recipe):
    """Work around the lazy CausalBias subclass conflict during observation only."""
    if recipe.model != "controls" or recipe.architecture.get("family") != "dense":
        yield
        return
    from controls import attention
    from torch.utils._python_dispatch import _disable_current_modes

    original = attention.causal_lower_right

    def factory(q, k):
        with _disable_current_modes():
            return original(q, k)

    with patch.object(attention, "causal_lower_right", factory):
        yield


class ScheduledModel(Model):
    """Execute optional long policies through the ordinary DDP forward call."""

    def __init__(self, cfg, plans):
        super().__init__(cfg)
        self._schedules = dict(plans)

    def forward(
        self,
        ids,
        mask,
        t,
        weight,
        segment=4096,
        group=16,
        ck=True,
        policy=None,
        evidence=None,
        teacher=None,
        seeds=None,
    ):
        n = ids.size(1)
        plan = self._schedules.get(n)
        if plan is None or not self.training or not ck:
            return super().forward(
                ids, mask, t, weight, segment, group, ck, policy, evidence, teacher, seeds
            )

        c = self.cfg
        blocks = n // 32
        check(
            ids.shape == (1, n)
            and 0 < n <= c.max_seq
            and n % 32 == 0
            and mask.shape == weight.shape == (1, blocks, 32)
            and t.shape == (1, blocks)
            and policy is None,
            "long execution requires one aligned row without a packed override",
        )
        if evidence is not None:
            check(
                evidence.shape == (1, blocks, 2) and evidence.dtype == torch.long,
                "expected absolute long evidence page IDs",
            )
        if teacher is not None:
            check(
                c.refinement == "diffusion"
                and teacher.shape == (1, n, c.teacher_dim or c.d_model),
                "invalid long teacher targets",
            )
            teacher = teacher.detach().reshape(1, blocks, 32, -1)
        else:
            check(c.refinement != "diffusion", "missing long teacher targets")

        whole = plan.mode == "whole"
        # The allocation check in the CE loop is safe only outside nested
        # replay. All replayed segments have ck=False and no memory test.
        check(
            (whole and plan.segment == n)
            or (plan.mode == "segment" and plan.keep == 0 and plan.limit_gib == 0),
            "conditional checkpoint inside replay",
        )
        total = 0
        carry = None
        for start in range(0, n, plan.segment):
            end = min(n, start + plan.segment)
            span = slice(start // 32, end // 32)
            args = (
                ids[:, start:end],
                mask[:, span],
                t[:, span],
                weight[:, span],
                carry,
                start,
                whole,
                None if evidence is None else evidence[:, span],
                None if teacher is None else teacher[:, span],
                seeds,
                (plan.keep, plan.chunk, plan.limit_gib),
            )
            part, carry = (
                self._segment(*args) if whole else stream_checkpoint(self._segment, *args)
            )
            total = total + part

        # Combine sufficient statistics across cuts before normalizing.
        loss, gain, usable, target, positive, mass, state_loss = total.unbind()
        route = gain / usable.clamp_min(1) + target / positive.clamp_min(1)
        return loss, route, mass.mean() / n, state_loss / n
