"""Compare generated tiny training rows against the untouched native CPU model."""

from hashlib import sha256

import pytest
import torch
from torch.utils._pytree import tree_flatten

from architecture import Model, preset
from selective_replay.policy import Policy
from stream_cast.candidate import Research


def _inputs(cfg, segments):
    # Reserve IDs 0 through 15 for the first page and the final probe. The
    # last query has to retrieve page zero across all intervening segments.
    n = 64 * segments
    ids = torch.randint(16, cfg.text_vocab, (1, n))
    pages = ids.view(-1, 16)
    pages[0] = pages[-3] = torch.arange(16)
    pages[-2, :8] = torch.arange(8)
    mask = torch.zeros(1, n // 32, 32, dtype=torch.bool)
    times = torch.ones(1, n // 32, dtype=torch.long)
    weights = torch.ones_like(mask, dtype=torch.float32)
    if cfg.decoder == "diffusion":
        mask[:, :, ::2] = True
        times.fill_(2)
        weights = mask.float() * 2
    return ids, mask, times, weights


def _bytes(x):
    return x.detach().reshape(-1).contiguous().view(torch.uint8)


def _same(left, right):
    assert left.device.type == right.device.type == "cpu"
    assert left.shape == right.shape and left.dtype == right.dtype
    assert torch.isfinite(left).all()
    assert torch.equal(_bytes(left), _bytes(right))


@torch.no_grad()
def _snapshot(ids, offset, prepared):
    """Digest the actual prepared bank and complete state without saving archive copies."""
    plan, bank, chosen, labels, state = prepared
    start, end = offset // 16, (offset + 64) // 16
    pages = ids.reshape(-1, 16)
    for archive in (state.keys, state.values, state.copy_ids):
        assert archive.start == 0 and archive.size(1) == end
    assert state.index.shape == (1, 2**19, 3) and state.index.dtype == torch.int32
    assert torch.equal(state.copy_ids.dense()[0], pages[:end].int())
    assert labels.pos.tolist() == [start, start + 2]
    assert torch.equal(chosen, labels.ids[..., :2])
    for j, selections in enumerate(chosen[0].tolist()):
        for slot, page in enumerate(selections):
            active = bank[5].valid[0, j, 16 * slot : 16 * (slot + 1)]
            if page == -1:
                assert not active.any()
            else:
                assert active.all() and 0 <= page < start + 2 * j - 1
                assert torch.equal(bank[5].ids[0, j, 16 * slot : 16 * (slot + 1)], pages[page])
    if end == len(pages):
        assert chosen[0, -1, 0].item() == 0
    digest = sha256()
    leaves, structure = tree_flatten((plan, bank, chosen, labels.ids, state))
    digest.update(str(structure).encode())
    for leaf in leaves:
        if isinstance(leaf, torch.Tensor):
            digest.update(str((leaf.dtype, tuple(leaf.shape))).encode())
            if leaf.numel():
                # A contiguous byte view lets hashlib consume the index in place.
                digest.update(_bytes(leaf).numpy())
        else:
            digest.update(repr(leaf).encode())
    return digest.digest()


@torch.no_grad()
def _native_prefix(model, ids):
    """Collect reference values separately so native training has no observers."""
    state = None
    records = []
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        for offset in range(0, ids.shape[1], 64):
            blocks = ids[:, offset : offset + 64].reshape(1, 2, 32)
            rot = model.rotation(blocks, offset)
            result = model.prepare(blocks, rot, past=state)
            records.append((offset, _snapshot(ids, offset, result)))
            state = result[-1]
    return records


class _Observed(Policy, Research):
    def prepare(self, blocks, rot, ck, training_labels, past, **kwargs):
        offset = 0 if past is None else 16 * past.keys.size(1)
        assert torch.equal(blocks.flatten(1), self.row[:, offset : offset + 64])
        result = super().prepare(blocks, rot, ck, training_labels, past, **kwargs)
        self.visits.append((offset, _snapshot(self.row, offset, result)))
        return result


def _forward(model, inputs, expected_visits=None):
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        result = model(*inputs, segment=64, group=16, ck=True, policy=None)
        loss = sum(value.sum() for value in result)
    if expected_visits is not None:
        assert model.visits == expected_visits
    loss.backward()
    return tuple(x.detach() for x in result)


def _gradients(native, trial):
    for (name, a), (other, b) in zip(
        native.named_parameters(), trial.named_parameters(), strict=True
    ):
        assert name == other and a.requires_grad == b.requires_grad
        if a.requires_grad:
            assert a.grad is not None and b.grad is not None, name
            assert a.grad.dtype == b.grad.dtype == torch.float32
            _same(a.grad, b.grad)
        else:
            assert a.grad is b.grad is None
    assert trial.table.weight.grad.count_nonzero()
    assert trial.write_kv.weight.grad.count_nonzero()
    assert trial.copy_head.gate.weight.grad.count_nonzero()


@pytest.mark.parametrize("decoder", ("diffusion", "ar"))
@pytest.mark.parametrize("segments", (1, 4, 16))
def test_streamed_carry_and_gradients(decoder, segments):
    cfg = preset(
        "tiny",
        decoder=decoder,
        hierarchy=decoder == "diffusion",
        ce_chunk=13,
        retrieval="lexical",
        supervision="none",
        copy_dim=64,
        refinement="deterministic",
        rounds=2,
    )
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(20261230)
        native = Model(cfg).train()
        trial = _Observed(cfg).train()
        trial.load_state_dict(native.state_dict(), strict=True)
        inputs = _inputs(cfg, segments)
        expected = _forward(native, inputs)
        visits = _native_prefix(native, inputs[0])
        trial.row = inputs[0]
        for schedule in ("cast", "head", "both"):
            trial.schedule = schedule
            trial.zero_grad(set_to_none=True)
            trial.visits = []
            with trial.one_row() as counts:
                actual = _forward(trial, inputs, visits)
            assert trial._lease is None
            assert counts.casts == counts.backward == 1
            assert counts.forward == segments * (3 if decoder == "diffusion" else 5)
            assert counts.replay > 0
            assert trial.visits == visits + visits[::-1]
            for left, right in zip(expected, actual, strict=True):
                _same(left, right)
            _gradients(native, trial)
