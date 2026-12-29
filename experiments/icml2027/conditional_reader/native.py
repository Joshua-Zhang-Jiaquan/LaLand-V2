"""One native predictor call per distinct final pair. No generation-side labels."""

from typing import NamedTuple

import torch
from torch.nn import functional as F

import model as block
from architecture import decoder
from data import check
from evaluation import lexical as audit, development as dev


class Prediction(NamedTuple):
    pair: tuple
    first: torch.Tensor
    generated: torch.Tensor
    hidden: torch.Tensor
    prepared: tuple


class _Observe:
    """Bind the exact release predictor to a read-only view to retain its bank."""

    predict = decoder.predict

    def __init__(self, model):
        self.model = model
        self.prepared = None
        self.first_hidden = None
        self.calls = 0

    def __getattr__(self, key):
        return getattr(self.model, key)

    def prepare(self, *args, **kwargs):
        check(
            self.prepared is None
            and kwargs.get("read_only")
            and args[2:4] == (False, False)
            and args[0].shape == (1, 1, 32)
            and bool(args[0].eq(self.cfg.mask_id).all()),
            "expected one masked read-only preparation",
        )
        result = self.model.prepare(*args, **kwargs)
        self.prepared = (args[1], result[0], result[1])
        return result

    def denoise(self, y, t, rot, plan, bank):
        check(
            all(x is v for x, v in zip((rot, plan, bank), self.prepared, strict=True))
            and int(t.item()) == 4 - self.calls,
            "native reveal changed the prepared representation",
        )
        h, aux, mass = self.model.denoise(y, t, rot, plan, bank)
        check(bool(torch.isfinite(mass).all()), "nonfinite native read")
        if self.calls == 0:
            self.first_hidden = h
        self.calls += 1
        return h, aux, mass


def _check_bank(state, index, pair, bank):
    """Verify the exact additive subtraction, recent count and active copy IDs."""
    check(len(bank) == 6 and state.history is None, "expected additive memory and active copy head")
    background, k, v, valid, count, read = bank
    check(
        k.size(3) == v.size(3) == 48
        and int(count.item()) == (index.size - 3) * 16
        and bool(valid.all())
        and bool(read.valid.all()),
        "wrong partition dimensions",
    )
    ids = torch.as_tensor(
        index.tokens[list(pair)].reshape(1, 1, 32), device=read.ids.device, dtype=torch.long
    )
    check(torch.equal(ids, read.ids), "copy head did not receive the chosen prefix IDs")
    expected = state.prior - block.state_of(k[:, :, :, 16:], v[:, :, :, 16:], valid[:, :, 16:])
    check(
        torch.equal(background, expected), "selected contributions remained in the additive state"
    )


def _run(model, state, index, decision, seed, protected):
    expected = decision.protected if protected else decision.lexical
    check(
        len(set(expected)) == 2 and min(expected) >= 0 and max(expected) < index.size - 1,
        "invalid proposed prefix pair",
    )
    diagnostics = {}
    if protected:
        # The proposal was produced exclusively from index.extend(clean_prefix).
        # Native selection substitutes the pair BEFORE partition and copy read.
        diagnostics["force"] = torch.tensor(
            expected, dtype=torch.long, device=model.bos.device
        ).view(1, 1, 2)
    observer = _Observe(model)
    first, y, pages, _ = observer.predict(state, seed=seed, diagnostics=diagnostics)
    pair = tuple(pages[0].tolist())
    check(
        observer.calls == 4
        and pair == expected == tuple(diagnostics["selected"][0, 0].tolist())
        and decision.lexical == tuple(diagnostics["shortlist"][0, 0, :2].tolist()),
        "native and CPU prefix decisions disagree",
    )
    if not protected:
        audit._route("lexical", diagnostics, list(pair), index.size)
    check(
        bool(torch.isfinite(first).all()) and bool(((0 <= y) & (y < model.cfg.text_vocab)).all()),
        "invalid generated block",
    )
    _check_bank(state, index, pair, observer.prepared[2])
    return Prediction(pair, first, y[0], observer.first_hidden, observer.prepared)


@torch.inference_mode()
def generate(model, state, index, seed):
    """No tasks, evidence, targets or alternative pair arguments are accepted."""
    c = model.cfg
    check(
        not model.training
        and model.predict.__func__ is decoder.predict
        and c.decoder == "diffusion"
        and c.retrieval == "lexical"
        and c.correction == "surviving"
        and c.memory == "additive"
        and c.copy_dim == 64
        and state.keys.size(1) == state.copy_ids.size(1) == index.size
        and index.size >= 4,
        "requires the same complete frozen lexical prefix",
    )
    decision = index.compare_routes()
    check(decision.protected[0] == decision.lexical[0], "protected rank changed")
    live = _run(model, state, index, decision, seed, False)
    changed = decision.protected != decision.lexical
    trial = _run(model, state, index, decision, seed, True) if changed else live
    return live, trial


@torch.inference_mode()
def metrics(model, prediction, target, stale=None):
    """Score after both native generations. Reuse the bank for causal diagnostics."""
    _, first, y, hidden, prepared = prediction
    n = len(target)
    check(n in (3, 4), "answer length")
    masked = dev.slot_logits(model, hidden, prepared[2], (0, 0, slice(0, 4)))
    observed = torch.full((1, 1, 32), model.cfg.mask_id, dtype=torch.long, device=model.bos.device)
    preds = [first]
    for k in range(1, n):
        observed[0, 0, k - 1] = target[k - 1]
        h, _, _ = model.denoise(observed, observed.new_full((1, 1), 4), *prepared)
        preds.append(dev.slot_logits(model, h, prepared[2], (slice(None), 0, k)))
    causal = F.cross_entropy(torch.cat(preds), target, reduction="none")
    masked_loss = F.cross_entropy(masked[:n], target)
    check(
        bool(torch.isfinite(causal).all()) and bool(torch.isfinite(masked_loss)),
        "invalid causal or masked scores",
    )
    out = dict(
        first=int(first.argmax(-1) == target[0]),
        exact=int((y[:n] == target).all()),
        first_nll=float(causal[0]),
        causal_nll=float(causal.mean()),
        masked_nll=float(masked_loss),
    )
    if stale is not None:
        out["stale"] = int((y[: len(stale)] == stale).all())
    return out
