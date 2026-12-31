"""Optional adapter for a caller-supplied evaluated cycle-four F2 on CPU."""

from itertools import islice

import torch

from cycle_four import model
from cycle_three.alignment import AlignedHead

from . import Emission, _id, check


class F2:
    """Batch one, exact native 32-slot AR order and blockwise clean commits."""

    def __init__(self, net):
        check(
            not net.training
            and net.bos.device.type == "cpu"
            and type(net) is model.previous.Model
            and type(net.refiner) is model.ResidualReader
            and type(net.copy_head) is AlignedHead
            and net.cfg in (model.preset("F2", "tiny"), model.preset("F2", "200m")),
            "expected a CPU cycle-four F2 in eval mode",
        )
        self.net = net
        self.vocab = net.cfg.text_vocab
        self.position = 0
        self.state = self.read = None
        self.y = self._empty()

    def _empty(self):
        return torch.full(
            (1, 1, 32), self.net.cfg.mask_id, dtype=torch.long, device="cpu"
        )

    def _check(self):
        check(
            not self.net.training and self.position < self.net.cfg.max_seq,
            "training mode or exhausted neural context",
        )

    @torch.no_grad()
    def prefill(self, prefix):
        check(
            self.position == 0 and self.read is None, "prefill requires a fresh reader"
        )
        it = iter(prefix)
        while chunk := tuple(islice(it, 4096)):
            self._check()
            check(self.position + len(chunk) <= self.net.cfg.max_seq, "prefix too long")
            aligned = len(chunk) // 32 * 32
            if aligned:
                block = torch.tensor([chunk[:aligned]], dtype=torch.long, device="cpu")
                self.state = self.net.commit(block, self.state, seeds=42)
                self.position += aligned
            for token in chunk[aligned:]:
                self.append(token)

    @torch.no_grad()
    def emit(self):
        self._check()
        slot = self.position % 32
        if self.read is None:
            rot = self.net.rotation(self.y, self.position - slot)
            plan, bank, _, _, probe = self.net.prepare(
                self.y, rot, False, False, self.state, seeds=42, read_only=True
            )
            self.read = rot, plan, bank, probe.proposals
        rot, plan, bank, _ = self.read
        h, _, _ = self.net.denoise(self.y, self.y.new_ones((1, 1)), rot, plan, bank)
        address = bank[5]
        terms = self.net.copy_head.terms(h, address)
        # logits() strips the 32 alignment features. terms() needs them intact.
        logits = self.net.logits(h[:, 0, slot])[0]
        return Emission(
            logits.numpy(),
            tuple(address.ids[0, 0].tolist()),
            tuple(address.valid[0, 0].tolist()),
            tuple(terms.pointer[0, 0, slot].tolist()),
            terms.log_keep[0, 0, slot].item(),
            terms.log_copy[0, 0, slot].item(),
        )

    @torch.no_grad()
    def append(self, token):
        self._check()
        slot = self.position % 32
        self.y[0, 0, slot] = _id(token, self.vocab)
        if slot == 31:
            if self.read is None:
                self.state = self.net.commit(self.y[:, 0], self.state, seeds=42)
            else:
                rot, _, _, latent = self.read
                self.state = self.net.prepare(
                    self.y,
                    rot,
                    False,
                    False,
                    self.state,
                    True,
                    seeds=42,
                    prepared_latent=latent,
                )
            self.read = None
            self.y = self._empty()
        self.position += 1
