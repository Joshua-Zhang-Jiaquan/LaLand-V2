"""Cycle-two reader with an optional, strictly prefix-conditioned span pointer."""

from dataclasses import asdict, dataclass
from typing import NamedTuple

import torch

from cycle_two import model as prior

from .alignment import AlignedHead

ARMS = {**prior.ARMS, "FF": dict(hierarchy=False, rounds=2, query_mode="fixed")}


@dataclass(frozen=True)
class Config(prior.Config):
    alignment: bool = True

    def __post_init__(self):
        super().__post_init__()
        if type(self.alignment) is not bool:
            raise ValueError("alignment must be a boolean")


def preset(arm, size="200m", *, alignment=True):
    base = prior.preset("F2" if arm == "FF" else arm, size)
    return Config(**{**asdict(base), **ARMS[arm]}, alignment=alignment)


class Address(NamedTuple):
    ids: torch.Tensor
    keys: torch.Tensor
    valid: torch.Tensor
    bias: torch.Tensor
    recent: torch.Tensor


class Model(prior.Model):
    def __init__(self, c):
        super().__init__(c)
        if c.alignment:
            # Preserve cycle-two initialization and the RNG stream exactly.
            with torch.random.fork_rng(devices=[self.bos.device] if self.bos.is_cuda else []):
                head = AlignedHead(c)
            head.load_state_dict({**head.state_dict(), **self.copy_head.state_dict()})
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
        result = super().prepare(
            blocks, rot, ck, training_labels, past, commit_only, diagnostics, *args, **kwargs
        )
        disabled = diagnostics and diagnostics.get("no_alignment")
        if commit_only or not self.cfg.alignment or disabled:
            return result
        plan, bank, chosen, aux, carry = result
        if len(bank) == 6:
            # Reuse the existing latest-page raw IDs. There is no new archive
            # search or write. A missing first page cannot match clean text.
            w = self.cfg.page_size
            tail = (
                blocks.new_full((len(blocks), 1, w), -1)
                if past is None
                else past.copy_ids.chunks[-1][:, -1:].long()
            )
            recent = torch.cat((tail, blocks[:, :-1, -w:]), dim=1)
            if diagnostics and diagnostics.get("shuffle"):
                recent = recent.roll(7, -1)
            bank = (*bank[:5], Address(*bank[5], recent))
        return plan, bank, chosen, aux, carry

    def denoise(self, noisy, t, rot, plan, bank, ck=False, keep_body=0, streamed=False):
        h, anchor, mass = super().denoise(noisy, t, rot, plan, bank, ck, keep_body, streamed)
        if len(bank) == 6 and isinstance(bank[5], Address):
            # Keep the bank immutable across generation steps. The final 32
            # channels travel with this call's hidden states only to CopyHead.
            read = bank[5]
            adjust = self.copy_head.adjustment(h, read.recent, noisy, read)
            h = torch.cat((h, adjust), dim=-1)
        return h, anchor, mass

    def logits(self, h):
        return super().logits(h[..., : self.cfg.d_model])

    def _ce(self, h, y, cache=None):
        return super()._ce(h[..., : self.cfg.d_model], y, cache)
