"""Iterative S30 variants with one exclusive bank per block."""

from dataclasses import asdict, dataclass, replace

import torch
from torch.nn import functional as F

import architecture
from architecture.copy_read import CopyHead, Terms
from campaign.matrix import catalog
from .local import LocalMixin
from .reader import Reader, feedback_enabled


@dataclass(frozen=True)
class Config(architecture.ModelConfig):
    query_mode: str = "legacy"
    evidence_readout: str = "pooled"
    local_window: int = 0
    latent_noise: float = 0.0
    teacher_supervision: bool = False
    span_copy: bool = False
    split_memory: bool = False

    def __post_init__(self):
        super().__post_init__()
        if (
            self.hierarchy
            or self.decoder != "ar"
            or self.retrieval != "lexical"
            or self.correction != "surviving"
            or self.memory != "additive"
            or self.location != "local"
            or not self.adjusted
            or self.copy_dim != 64
        ):
            raise ValueError("expected the flat S30 memory and AR decoder")
        if self.query_mode not in ("legacy", "projection", "fixed", "evolving"):
            raise ValueError("invalid reader query")
        if (
            self.evidence_readout not in ("pooled", "slots")
            or type(self.local_window) is not int
            or self.local_window not in (0, 256)
        ):
            raise ValueError("invalid evidence readout or local window")
        if type(self.rounds) is not int or self.rounds not in (1, 2, 4):
            raise ValueError("invalid reader depth")
        if any(
            type(x) is not bool
            for x in (self.span_copy, self.split_memory, self.teacher_supervision)
        ):
            raise ValueError("reader flags must be boolean")
        if (
            type(self.latent_noise) not in (int, float)
            or not 0 <= self.latent_noise <= 1
            or (self.latent_noise and not self.teacher_supervision)
            or self.refinement != ("diffusion" if self.teacher_supervision else "deterministic")
        ):
            raise ValueError("inconsistent latent objective")
        if self.query_mode == "legacy" and (
            self.teacher_supervision
            or self.split_memory
            or self.evidence_readout != "pooled"
            or self.rounds != 2
            or not self.tied
        ):
            raise ValueError("legacy S30 requires pooled tied two-step deterministic refinement")
        if self.split_memory and (
            self.evidence_readout != "pooled" or self.query_mode == "projection"
        ):
            raise ValueError("split weighting requires a pooled linear reader")


class SpanHead(CopyHead):
    """Favor contiguous evidence when the previous prediction favored its predecessor."""

    def __init__(self, c):
        super().__init__(c)
        self.continue_logit = torch.nn.Parameter(torch.tensor(-1.0))

    def terms(self, h, read):
        terms = super().terms(h, read)
        # The old prediction is prefix-causal. Never wrap across a page or block boundary.
        prob = terms.pointer.exp().unflatten(-1, (2, 16))
        prior = F.pad(prob[..., :-1, :, :-1], (1, 0, 0, 0, 1, 0)).flatten(-2)
        logits = terms.pointer + self.continue_logit.sigmoid() * prior
        return Terms(logits.log_softmax(-1), terms.log_keep, terms.log_copy)


class Model(LocalMixin, architecture.Model):
    def __init__(self, c):
        # Consume exactly S30's RNG stream before introducing new weights, including
        # for the untied and supervised controls. Every arm starts from scratch.
        base = replace(
            c,
            query_mode="legacy",
            refinement="deterministic",
            rounds=2,
            tied=True,
            teacher_supervision=False,
            latent_noise=0.0,
            evidence_readout="pooled",
            split_memory=False,
            span_copy=False,
        )
        super().__init__(base)
        self.cfg = c
        if c.query_mode != "legacy":
            self.refiner = Reader.from_baseline(c, self.refiner)
        if c.span_copy:
            head = SpanHead(c)
            head.load_state_dict(
                {**self.copy_head.state_dict(), "continue_logit": head.continue_logit}
            )
            self.copy_head = head

    def prepare(
        self,
        blocks,
        rot,
        ck=False,
        training_labels=True,
        past=None,
        commit_only=False,
        diagnostics=None,
        *args,
        **kwargs,
    ):
        # Preserve hooks in both packed and read-only prediction. Do not mutate
        # the model or retain a previous request's diagnostic mode.
        diag = diagnostics if diagnostics is not None else {}
        if diag.get("no_memory"):
            diag.update(no_linear=True, no_sparse=True, no_copy=True)
        token = feedback_enabled.set(not diag.get("no_feedback", False))
        try:
            return super().prepare(
                blocks, rot, ck, training_labels, past, commit_only, diagnostics, *args, **kwargs
            )
        finally:
            feedback_enabled.reset(token)


ARMS = {
    "A0": dict(query_mode="legacy"),
    "A1": dict(query_mode="projection", rounds=1),
    "A2": dict(query_mode="evolving", rounds=1),
    "A3": dict(query_mode="fixed"),
    "A4": dict(query_mode="evolving"),
    "A5": dict(query_mode="evolving", rounds=4),
    # The original trainer uses refinement='diffusion' to request a detached
    # teacher. Only positive latent_noise invokes the cosine sampling path.
    "A6": dict(
        query_mode="evolving", refinement="diffusion", teacher_supervision=True, latent_noise=1.0
    ),
    "A7": dict(query_mode="evolving", refinement="diffusion", teacher_supervision=True),
    "A8": dict(query_mode="evolving", tied=False),
}
REPAIRS = {
    "slots": dict(evidence_readout="slots"),
    "span": dict(span_copy=True),
    "local": dict(local_window=256),
    "split": dict(split_memory=True),
}


def preset(arm, size="200m", repair=None):
    source = catalog("17-lexical")["30-flat-ar-loop"]
    base = architecture.preset(**{**source, "size": size})
    options = dict(ARMS[arm])
    if size == "1b" and options.get("teacher_supervision"):
        options["teacher_dim"] = 640
    if repair:
        options.update(REPAIRS[repair])
    return Config(**{**asdict(base), **options})
