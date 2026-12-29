"""A non-mutating R=8 view. Only the shared latent state cell may run more times."""

from dataclasses import asdict
import hashlib

import torch

from data import check
from evaluation import inference
from evaluation.long_context import digest, is_hash


def compatible(model):
    from architecture import Model

    c = model.cfg
    check(
        isinstance(model, Model)
        and not model.training
        and all(not child.training for child in model.modules())
        and c.refinement in ("deterministic", "diffusion")
        and c.tied is True
        and c.location in ("local", "persistent")
        and c.rounds in (1, 2, 4)
        and c.steps == 4
        and c.loops == 1
        and model.refiner is not None
        and model.refiner.cfg == c
        and len(model.refiner.cells) == 1,
        "R=8 requires an eval-mode tied state cell trained for 1, 2 or 4 rounds",
    )


class Eight:
    """Expose just the methods used by the frozen suffix and continuation readers.

    The original model and config are never rewritten. Persistent prefill, parallel
    suffix preparation and next-block prediction all receive the same depth.
    """

    def __init__(self, model):
        compatible(model)
        self._model = model

    @property
    def training(self):
        return self._model.training

    @property
    def cfg(self):
        return self._model.cfg

    @property
    def bos(self):
        return self._model.bos

    def _check(self):
        check(not torch.is_grad_enabled() and not self.training, "diagnostic inference only")

    def commit(self, ids, state=None, seeds=None):
        self._check()
        return self._model.commit(ids, state, seeds=seeds, diagnostics={"rounds": 8})

    def rotation(self, blocks, offset):
        self._check()
        return self._model.rotation(blocks, offset)

    def prepare(self, blocks, rot, ck, training_labels, past):
        self._check()
        check(ck is False and training_labels is False, "no labels or training hooks")
        return self._model.prepare(blocks, rot, False, False, past, diagnostics={"rounds": 8})

    def predict(self, state, *, seed, generate, prefix, diagnostics, return_state):
        self._check()
        check(type(diagnostics) is dict and not diagnostics, "no inference overrides")
        diagnostics["rounds"] = 8
        return self._model.predict(
            state,
            seed=seed,
            generate=generate,
            prefix=prefix,
            diagnostics=diagnostics,
            return_state=return_state,
        )

    def denoise(self, noisy, t, rot, plan, bank):
        self._check()
        return self._model.denoise(noisy, t, rot, plan, bank)

    def score_slots(self, h, bank, selection, *, copy=True):
        self._check()
        check(copy is True, "no head override")
        return self._model.score_slots(h, bank, selection, copy=True)

    def logits(self, h):
        self._check()
        check(not self.cfg.copy_dim, "deployed score must include the copy head")
        return self._model.logits(h)


def _tensor_hash(t):
    if t is None:
        return None
    h = hashlib.sha256(str((t.dtype, tuple(t.shape))).encode())
    data = t.detach().contiguous().reshape(-1).view(torch.uint8)
    for chunk in data.split(8 * 1024 * 1024):
        h.update(chunk.cpu().numpy())
    return h.hexdigest()


def weights(model):
    """Hash parameters and buffers, including nonpersistent projections, in bounded chunks."""
    compatible(model)
    return digest(
        dict(
            config=asdict(model.cfg),
            parameters={k: _tensor_hash(v) for k, v in model.named_parameters()},
            buffers={k: _tensor_hash(v) for k, v in model.named_buffers()},
        )
    )


@torch.no_grad()
def sentinel(model):
    x = (
        torch.arange(103, device=model.bos.device, dtype=torch.long) * 23 + 11
    ) % model.cfg.text_vocab
    ctx = inference.prefill(model, x[None], seeds=425)
    logits, _, pages, _, _ = inference.read(model, ctx)
    return digest(
        dict(
            logits=_tensor_hash(logits),
            pages=_tensor_hash(pages),
            latent=_tensor_hash(ctx.state.latent),
        )
    )


def fingerprint(model, view):
    check(isinstance(view, Eight) and view._model is model, "unmatched diagnostic")
    state = weights(model)
    native = sentinel(model)
    diagnostic = sentinel(view)
    check(sentinel(model) == native, "native sentinel changed across diagnostic reads")
    return dict(state=state, native=native, diagnostic=diagnostic)


def validate(checks, enabled):
    if not enabled:
        check(checks is None, "unexpected diagnostic receipt")
        return
    check(
        isinstance(checks, dict)
        and checks.keys() == {"before", "after"}
        and checks["before"] == checks["after"]
        and checks["before"].keys() == {"state", "native", "diagnostic"}
        and all(is_hash(v) for v in checks["before"].values()),
        "inference state or sentinel changed",
    )
