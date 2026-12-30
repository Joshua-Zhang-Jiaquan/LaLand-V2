"""Generated CPU data only. The unknown answer block is never provided."""

from unittest.mock import patch

import pytest
import torch

import model as block
from architecture import build_model, memory, network, preset
from binding_horizon.reads import prepare
from evaluation import linked
from read_horizon.scoring import _stamp


def _model():
    cfg = preset(
        "tiny",
        retrieval="lexical",
        supervision="none",
        copy_dim=64,
        encoder_layers=1,
        denoiser_layers=1,
    )
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(107)
        return build_model(cfg).eval().requires_grad_(False)


def _bf16():
    return torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False)


def _prefix(matches):
    pages = torch.full((260, 16), 91, dtype=torch.long)
    pages[[*matches, 259]] = torch.arange(16)
    return pages


@pytest.mark.parametrize(
    "matches,full,short",
    [
        ((0, 5), (5, 0), (258, 257)),
        ((0, 6), (6, 0), (6, 258)),
        ((6, 7), (7, 6), (7, 6)),
    ],
)
@torch.inference_mode()
def test_absolute_pages_native_reveal_and_direct_omission(matches, full, short):
    model = _model()
    pages = _prefix(matches)
    with _bf16():
        past = model.commit(pages.view(1, -1))
        before = _stamp(past)
        native, info = linked._read(model, past, 42, "learned")
        assert tuple(info["pages"]) == full
        reads = prepare(model, past, 42)
        assert tuple(reads) == ("FF", "RF", "FR", "RR")
        assert _stamp(past) == before
        assert network.Model.prepare.__globals__["memory"] is memory
        ref = linked._predict(model, native, 42)
        out = linked._predict(model, reads["FF"][0], 42)
        assert all(torch.equal(x, y) for x, y in zip(ref, out, strict=True))

        keys, values = past.keys.dense(), past.values.dense()
        writes = block.state_of(keys, values)
        for arm, ((rot, plan, bank), pair) in reads.items():
            assert pair == (short if arm[1] == "R" else full)
            assert type(pair) is tuple and all(type(i) is int for i in pair)
            assert all(torch.equal(x, y) for x, y in zip(rot, native[0], strict=True))
            assert torch.equal(plan, reads[arm[0] + "F"][0][1])
            residual, k, v, valid, bg, copy = bank
            assert bool(valid.all()) and bool(copy.valid.all())
            assert torch.equal(copy.ids, pages[list(pair)].reshape(1, 1, 32))
            for actual, dense in ((k, keys), (v, values)):
                expected = dense[:, [259, *pair]].transpose(1, 2).reshape_as(actual)
                assert torch.equal(actual, expected)
            # Independent positive reference omits the latest and the selected
            # pages before summation. The live FP32 subtraction can round.
            start = 6 if arm[0] == "R" else 0
            keep = [p for p in range(start, 259) if p not in pair]
            assert bg.item() == len(keep) * 16
            reference = writes[:, keep].sum(1, keepdim=True, dtype=torch.float64)
            torch.testing.assert_close(residual.double(), reference, rtol=5e-5, atol=5e-4)
        if full == short:
            for a, b in (("FF", "FR"), ("RF", "RR")):
                x = linked._predict(model, reads[a][0], 42)
                y = linked._predict(model, reads[b][0], 42)
                assert all(torch.equal(i, j) for i, j in zip(x, y, strict=True))


@torch.inference_mode()
def test_boundary_moves_after_the_next_commit():
    model = _model()
    with _bf16():
        past = model.commit(_prefix((0, 6)).view(1, -1))
        before = _stamp(past)
        early = prepare(model, past, 42)
        # Page 6 leaves the span. The visible page of the first query is
        # now a historical hit, with a fallback to the intervening page.
        following = torch.cat((torch.full((16,), 91), torch.arange(16)))
        newer = model.commit(following.view(1, -1), past)
        late = prepare(model, newer, 43)
        assert early["FR"][1] == (6, 258)
        assert late["FF"][1] == (259, 6)
        assert late["RR"][1] == (259, 260)
        assert late["RF"][0][2][4].item() == 252 * 16
        assert _stamp(past) == before


@torch.inference_mode()
def test_reject_invalid_archive_seed_or_execution_context():
    model = _model()
    with _bf16():
        past = model.commit(_prefix((0, 5)).view(1, -1))
        with pytest.raises(ValueError, match="seed"):
            prepare(model, past, True)
        with pytest.raises(ValueError, match="carry"):
            prepare(model, past._replace(copy_ids=None), 42)
        with pytest.raises(ValueError, match="archive"):
            prepare(model, past._replace(copy_ids=past.copy_ids._replace(chunks=())), 42)
        with pytest.raises(ValueError, match="native route"):
            prepare(model, past._replace(index=torch.full_like(past.index, -1)), 42)
        with pytest.raises(ValueError, match="token count"):
            prepare(model, past._replace(prior=past.full), 42)
    with pytest.raises(ValueError, match="autocast"):
        prepare(model, past, 42)


@torch.inference_mode()
def test_reject_pointer_corruption_and_prefix_mutation():
    model = _model()
    with _bf16():
        past = model.commit(_prefix((0, 5)).view(1, -1))
        original = model.copy_head.prepare

        def wrong_ids(*args):
            result = original(*args)
            return result._replace(ids=result.ids.roll(1, -1))

        with patch.object(model.copy_head, "prepare", wrong_ids):
            with pytest.raises(ValueError, match="chosen absolute pages"):
                prepare(model, past, 42)

        def write_to_unselected_page(*args):
            # Simulate a side effect outside the visible search results.
            past.copy_ids.chunks[0][0, 1, 0] = 90
            return original(*args)

        with patch.object(model.copy_head, "prepare", write_to_unselected_page):
            with pytest.raises(ValueError, match="prefix mutated"):
                prepare(model, past, 42)
