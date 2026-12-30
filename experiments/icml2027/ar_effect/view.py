"""Observe one frozen flat AR trajectory with the original four plan interventions."""

from dataclasses import replace

import torch
from torch.utils._pytree import tree_leaves

from architecture import ModelConfig, network, preset
from architecture.copy_read import CopyHead
from architecture.refinement import Cell, Refinement
from confirmation_training.binding import bind
from loop_effect import view as original

ARMS = original.ARMS


def _config(size):
    return preset(
        size,
        hierarchy=False,
        decoder="ar",
        retrieval="lexical",
        supervision="none",
        copy_dim=64,
        refinement="deterministic",
        rounds=2,
    )


_S30 = _config("200m")
_TINY = _config("tiny")


def _check(model, blocks, rot, past, seed, read_only):
    if not torch.is_inference_mode_enabled() or (
        torch.is_autocast_enabled("cpu") and torch.get_autocast_dtype("cpu") != torch.bfloat16
    ):
        raise ValueError("use inference_mode with native FP32 or CPU BF16 autocast")
    if type(model) is not network.Model or any(m.training for m in model.modules()):
        raise ValueError("expected a native evaluation model")
    c = model.cfg
    # Generated tests can reduce layer counts while keeping the flat decoder and reader.
    expected = _S30
    if type(c) is ModelConfig and c.name == "tiny":
        expected = replace(
            _TINY, encoder_layers=c.encoder_layers, denoiser_layers=c.denoiser_layers
        )
    ref = model.refiner
    if not (
        type(c) is ModelConfig
        and c == expected
        and len(model.encoder) == 0
        and len(model.body) == c.encoder_layers + c.denoiser_layers
        and type(model.copy_head) is CopyHead
        and type(ref) is Refinement
        and ref.cfg == c
        and len(ref.cells) == 1
        and type(ref.cells[0]) is Cell
        and ref.cells[0].clock is None
        and ref.cells[0].gate is not None
    ):
        raise ValueError("expected S30 flat AR with local tied lexical refinement")
    if any(
        p.requires_grad or not p.is_cpu or p.dtype != torch.float32
        for p in (*model.parameters(), *model.buffers())
    ):
        raise ValueError("freeze all CPU FP32 weights")
    if any(torch.is_tensor(t) and not t.is_cpu for t in tree_leaves((blocks, rot, past, seed))):
        raise ValueError("CPU inputs only")
    if not (
        type(read_only) is bool
        and torch.is_tensor(blocks)
        and blocks.dtype == torch.long
        and blocks.ndim == 3
        and blocks.size(-1) == 32
        and blocks.numel()
        and isinstance(rot, (tuple, list))
        and len(rot) == 2
        and all(
            torch.is_tensor(r)
            and r.dtype == torch.float32
            and r.shape == (1, blocks.size(1), 1, 32, c.dh // 2)
            for r in rot
        )
        and (
            past is None
            or (
                type(past) is network.Carry
                and past.encoder == ()
                and past.latent is None
                and past.proposals is None
                and past.last.shape == (len(blocks), 1, c.d_model)
                and past.copy_ids is not None
            )
        )
    ):
        raise ValueError("expected aligned blocks and matching flat local carry")
    offset = 0 if past is None else past.keys.size(1) * 16
    if (
        offset % 32
        or offset + blocks.size(1) * 32 > c.max_seq
        or (read_only and blocks.size(1) != 1)
        or (not read_only and ((blocks < 0) | (blocks >= c.text_vocab)).any())
    ):
        raise ValueError("expected a single read-only query or clean suffix within context")


# The local refiner observes the same pooled condition and deterministic updates in both
# stacks. Bind its existing observer privately, preserving the original S21 guard.
prepare = bind(original.prepare, _check=_check)
