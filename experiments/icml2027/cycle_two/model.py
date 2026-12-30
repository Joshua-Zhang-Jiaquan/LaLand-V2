"""Cycle two. Hold the writer, decoder and lookup fixed within each paired comparison."""

from dataclasses import asdict, dataclass, replace
from typing import NamedTuple

import torch
from torch.nn import functional as F

import architecture
from architecture.copy_read import CopyHead, Terms
from iterative.local import LocalMixer
from iterative.reader import feedback_enabled

from .reader import Reader

ARMS = {
    "F1": dict(hierarchy=False, rounds=1),
    "F2": dict(hierarchy=False, rounds=2),
    "H1": dict(hierarchy=True, rounds=1),
    "H2": dict(hierarchy=True, rounds=2),
    "HF": dict(hierarchy=True, rounds=2, query_mode="fixed"),
    "HD": dict(hierarchy=True, rounds=2, teacher_supervision=True, latent_noise=1.0),
    "HT": dict(hierarchy=True, rounds=2, teacher_supervision=True),
}


@dataclass(frozen=True)
class Config(architecture.ModelConfig):
    query_mode: str = "evolving"
    evidence_readout: str = "slots"
    local_window: int = 256
    latent_noise: float = 0.0
    teacher_supervision: bool = False

    def __post_init__(self):
        super().__post_init__()
        if (
            self.retrieval != "lexical"
            or self.decoder != "ar"
            or not self.adjusted
            or self.memory != "additive"
            or self.correction != "surviving"
            or self.copy_dim != 64
            or self.location != "local"
            or self.evidence_readout != "slots"
            or not self.tied
            or self.local_window != 256
            or type(self.local_window) is not int
        ):
            raise ValueError("invalid cycle two memory or writer")
        if (
            self.query_mode not in ("fixed", "evolving")
            or type(self.rounds) is not int
            or self.rounds not in (1, 2)
            or type(self.teacher_supervision) is not bool
            or type(self.latent_noise) is not float
            or self.latent_noise not in (0.0, 1.0)
            or (self.latent_noise and not self.teacher_supervision)
            or self.refinement != ("diffusion" if self.teacher_supervision else "deterministic")
        ):
            raise ValueError("invalid cycle two update")


def preset(arm, size="200m"):
    opts = ARMS[arm]
    supervised = opts.get("teacher_supervision", False)
    c = architecture.preset(
        size,
        retrieval="lexical",
        decoder="ar",
        copy_dim=64,
        supervision="none",
        refinement="diffusion" if supervised else "deterministic",
        teacher_dim=640 if supervised and size == "1b" else 0,
    )
    if size == "1b":
        # Count the embedding table, tied pointer, writer and recurrent projections.
        c = replace(c, ffn=3968, body_ffn=3968)
    return Config(**{**asdict(c), **opts})


class Address(NamedTuple):
    ids: torch.Tensor
    keys: torch.Tensor
    valid: torch.Tensor
    bias: torch.Tensor


class EvidenceHead(CopyHead):
    """The same normalized evidence posterior for training and autoregressive scoring."""

    def terms(self, h, read):
        base = super().terms(h, read)
        pointer = F.log_softmax(base.pointer + read.bias, -1)
        return Terms(pointer, base.log_keep, base.log_copy)


class Model(architecture.Model):
    def __init__(self, c):
        # Match the entire initial random stream, even for supervised variants.
        # The inherited model keeps H layers in the writer only in hierarchical arms.
        super().__init__(
            replace(c, refinement="deterministic", teacher_supervision=False, latent_noise=0.0)
        )
        self.cfg = c
        self.encoder.insert(0, LocalMixer(c).apply(self._init))
        self.refiner = Reader(c)
        self.copy_head = EvidenceHead(c)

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
        **kwargs
    ):
        diag = diagnostics if diagnostics is not None else {}
        if diag.get("no_memory"):
            diag.update(no_linear=True, no_sparse=True, no_copy=True)
        token = feedback_enabled.set(not diag.get("no_feedback", False))
        try:
            result = super().prepare(
                blocks, rot, ck, training_labels, past, commit_only, diagnostics, *args, **kwargs
            )
        finally:
            feedback_enabled.reset(token)
        if commit_only:
            return result
        (plan, bias), bank, chosen, aux, carry = result
        if len(bank) == 6:
            bank = (*bank[:5], Address(*bank[5], bias))
        return plan, bank, chosen, aux, carry
