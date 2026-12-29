"""Stream checkpoint tests with real recurrent carry, teacher targets and page archives."""

from unittest.mock import patch

import pytest
import torch
from torch.utils._pytree import tree_map

import architecture
from architecture import network
from architecture.tests.profile_retention import _nested, measure


@pytest.mark.parametrize("latent", [False, True])
def test_segment_lifetime_and_exact_backwards(latent):
    nested, old = measure(segments=8, group=4, latent=latent)
    flat, new = measure(segments=8, group=4, flat=True, latent=latent)
    assert old.keys() == new.keys()
    assert nested["objective"] == flat["objective"]
    for name in old:
        torch.testing.assert_close(old[name], new[name], rtol=0, atol=0, msg=name)
    assert flat["logical_ratio"] == 0.5 and nested["logical_ratio"] == 1.5
    for key in ("rotary_bytes", "decoder_bank_bytes"):
        assert nested[key] > 0 and flat[key] == 0
    for kind in ("kv", "factors", "route", "copy_ids", "index", "recurrent"):
        assert 0 < flat["unique_storage"][kind] < nested["unique_storage"][kind]


def test_every_prefix_tensor_matches_with_stochastic_latents():
    torch.manual_seed(201)
    cfg = architecture.preset(
        "tiny",
        memory="gated",
        retrieval="indexed",
        supervision="both",
        copy_dim=64,
        refinement="diffusion",
        rounds=2,
        location="persistent",
        decoder="ar",
        teacher_dim=24,
        encoder_layers=1,
        denoiser_layers=1,
    )
    m = architecture.build_model(cfg)
    ids = torch.randint(96, (1, 288))
    teacher = torch.randn(1, 288, 24)
    evidence = torch.full((1, 9, 2), -1, dtype=torch.long)
    evidence[:, -1] = torch.tensor([2, 3])
    noise = architecture.corruption(ids, ids.eq(-1), 99, decoder=cfg.decoder)
    original = m._segment

    def run(inputs, implementation):
        frames = []

        def snapshot(*args):
            outputs, carry = original(*args)
            frames.append(
                tree_map(
                    lambda t: t.detach().clone() if torch.is_tensor(t) else t, (outputs, carry)
                )
            )
            return outputs, carry

        with (
            patch.object(network, "stream_checkpoint", implementation),
            patch.object(m, "_segment", snapshot),
        ):
            m(
                inputs,
                *noise,
                segment=64,
                group=2,
                teacher=teacher,
                seeds=[98765],
                evidence=evidence,
            )
        return frames

    before = run(ids, _nested)
    after = run(ids, network.stream_checkpoint)
    assert len(before) == len(after) == 5
    for old, new in zip(before, after, strict=True):
        torch.testing.assert_close(old, new, rtol=0, atol=0)
    changed = ids.clone()
    changed[:, -32:] = (changed[:, -32:] + 11) % cfg.text_vocab
    other = run(changed, network.stream_checkpoint)
    for old, new in zip(after[:-1], other[:-1], strict=True):
        torch.testing.assert_close(old, new, rtol=0, atol=0)
    assert not torch.equal(after[-1][1].full, other[-1][1].full)


def test_packed_never_enters_stream_checkpoint():
    m = architecture.build_model(architecture.preset("tiny", copy_dim=64))
    ids = torch.randint(96, (1, 128))
    with patch.object(network, "stream_checkpoint", side_effect=AssertionError("streamed")):
        row, router, _, _ = m(ids, *architecture.corruption(ids, ids.eq(-1), 83), policy=(1, 32, 0))
        (row + router).sum().backward()
