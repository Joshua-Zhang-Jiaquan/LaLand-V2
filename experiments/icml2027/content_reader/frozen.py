"""A frozen, synthetic-only address diagnostic over already-selected prefix pages."""

import hashlib
import json
from pathlib import Path
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F


KERNEL_SHA256 = "a4d4de9deb0d562858e85f6601e8d508c91e2fcfdf94d49b556762789f6f29e7"


def _load():
    raw = Path(__file__).with_name("kernel.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != KERNEL_SHA256:
        raise ValueError("frozen reader artifact digest mismatch")
    record = json.loads(raw)
    if record["format"] != "laland-synthetic-overlap-v1" or record["shape"] != [32, 16, 16]:
        raise ValueError("unsupported frozen reader artifact")
    weights = torch.tensor(record["values"], dtype=torch.float32, device="cpu")
    if weights.shape != (32, 16, 16) or not weights.isfinite().all():
        raise ValueError("invalid frozen reader weights")
    return weights


class Address(NamedTuple):
    """The last two dimensions of log_pointer are destination and source slots."""

    ids: torch.Tensor
    valid: torch.Tensor
    log_pointer: torch.Tensor
    informative: torch.Tensor

    @torch.no_grad()
    def top(self):
        """Top unique token and conditional mass. Abstain with (-1,0) on flat scores."""
        with torch.autocast(self.ids.device.type, enabled=False):
            same = (self.ids.unsqueeze(-1) == self.ids.unsqueeze(-2)) & self.valid.unsqueeze(-1)
            # Aggregate all matching source addresses, including cross-page duplicates.
            probabilities = self.log_pointer.exp() @ same.float()
            probabilities = probabilities.masked_fill(~self.valid.unsqueeze(-2), -1)
            best = probabilities.amax(-1)
            winners = probabilities == best.unsqueeze(-1)
            # Deterministic tie break independent of page order.
            tokens = torch.where(winners, self.ids.unsqueeze(-2), torch.iinfo(torch.long).max).amin(
                -1
            )
            return torch.where(self.informative, tokens, -1), torch.where(
                self.informative, best, 0.0
            )


class FrozenReader(nn.Module):
    """No learned vocabulary, new search, answer metadata or hidden-state inputs."""

    def __init__(self):
        super().__init__()
        self.register_buffer("kernel", _load(), persistent=False)
        self.eval()

    @torch.no_grad()
    def forward(self, visible, selected_ids, valid=None):
        """visible [...,16] and selected_ids [...,2,16] must come from a clean prefix.

        Omitted validity uses -1 for padding. Supply a boolean mask with exactly
        the shape of selected_ids if padded lookups use a valid token such as 0.
        """
        if (
            visible.ndim < 1
            or visible.size(-1) != 16
            or selected_ids.shape != (*visible.shape[:-1], 2, 16)
            or visible.dtype not in (torch.long, torch.int32)
            or selected_ids.dtype not in (torch.long, torch.int32)
        ):
            raise ValueError("expected integer visible [...,16] and selected_ids [...,2,16]")
        if (
            self.kernel.device != visible.device
            or selected_ids.device != visible.device
            or self.kernel.dtype != torch.float32
        ):
            raise ValueError("keep the FP32 reader and integer IDs on the same device")
        if valid is None:
            valid = selected_ids >= 0
        if (
            valid.shape != selected_ids.shape
            or valid.dtype != torch.bool
            or valid.device != visible.device
        ):
            raise ValueError("validity must match the selected token IDs")
        valid = valid & (selected_ids >= 0)
        dims = visible.shape[:-1]
        equal = visible[..., None, :, None] == selected_ids.unsqueeze(-2)
        equal = equal & valid.unsqueeze(-2)
        with torch.autocast(visible.device.type, enabled=False):
            # Each page has an independent left pad. There is no wraparound.
            inputs = F.pad(equal.reshape(-1, 16, 16).float(), (15, 0))
            output = F.conv1d(inputs, self.kernel)
            scores = output.reshape(*dims, 2, 32, 16).transpose(-3, -2).flatten(-2)
            valid = valid.flatten(-2)
            support = valid.unsqueeze(-2)
            high = scores.masked_fill(~support, -torch.inf).amax(-1)
            low = scores.masked_fill(~support, torch.inf).amin(-1)
            informative = high > low
            # A flat distribution provides no content discrimination. An empty
            # distribution has no valid token. Both abstain in standalone mode.
            logp = F.log_softmax(scores.masked_fill(~support, -1e30), -1)
            logp = logp.masked_fill(~support, -torch.inf)
        return Address(selected_ids.long().flatten(-2), valid, logp, informative)

    @torch.no_grad()
    def from_prefix(self, prefix, selected):
        """Read two page IDs from a committed [B,N] prefix. N is a multiple of 32."""
        if (
            prefix.ndim != 2
            or prefix.size(1) % 32
            or prefix.dtype not in (torch.long, torch.int32)
            or selected.shape != (len(prefix), 2)
            or selected.dtype not in (torch.long, torch.int32)
            or selected.device != prefix.device
        ):
            raise ValueError("expected committed [B,N] integer prefix and [B,2] selected pages")
        count = prefix.size(1) // 16
        invalid = (selected != -1) & ((selected < 0) | (selected >= count - 1))
        duplicate = (selected[:, 0] == selected[:, 1]) & (selected[:, 0] >= 0)
        if invalid.any() or duplicate.any():
            raise ValueError("supply unique historical pages before automatic recency, or -1")
        if not count:
            visible = prefix.new_full((len(prefix), 16), -1)
            return self(visible, prefix.new_full((len(prefix), 2, 16), -1))
        visible = prefix[:, -16:]
        batch = torch.arange(len(prefix), device=prefix.device)[:, None]
        pages = prefix.reshape(len(prefix), count, 16)[batch, selected.long().clamp_min(0)]
        return self(visible, pages.masked_fill(selected[..., None] < 0, -1))
