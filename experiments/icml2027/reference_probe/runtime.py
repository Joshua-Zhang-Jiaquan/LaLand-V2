"""Single-request Qwen text inference for synthetic checks on pinned Transformers 5.3.0."""

from contextlib import ExitStack, contextmanager
from importlib.metadata import version
from pathlib import Path

import torch
from iterative.comparison import NATIVE, SHARDS, check, rope
from qwen4b import PRIMARY, manifest
from reference_audit import snapshot
from torch.nn import functional as F


class Truncated(ValueError):
    """The requested sequence or state did not survive the runtime."""


def complete(ok, message):
    if not ok:
        raise Truncated(message)


@contextmanager
def _continue_gdn(gdn, cache):
    """Carry both GDN states on a multi-token continuation. Restore on every exit.

    Transformers 5.3.0 supplies the old states only to its single-token path. Its
    multi-token path replaces conv_states before the convolution and passes None
    to the chunk kernel. Wrap just these two calls on this private instance.
    """
    i = gdn.layer_idx
    history, state = cache.conv_states[i], cache.recurrent_states[i]
    check(history is not None and state is not None, "missing linear history")
    conv, delta = gdn.causal_conv1d_fn, gdn.chunk_gated_delta_rule
    used = []

    def convolve(*, x, weight, bias, activation, seq_idx):
        check(activation == "silu" and seq_idx is None, "unsupported convolution")
        k = weight.shape[1]
        check(history.shape[-1] == k and k > 1, "wrong convolution state")
        joined = torch.cat((history[..., 1:], x), dim=-1)
        cache.conv_states[i] = joined[..., -k:].clone()
        used.append("conv")
        if conv is None:
            return F.silu(F.conv1d(joined, weight[:, None], bias, groups=weight.shape[0]))
        return conv(x=joined, weight=weight, bias=bias, activation=activation, seq_idx=None)[
            ..., -x.shape[-1] :
        ]

    def recurrent(*args, initial_state, output_final_state, **kwargs):
        check(initial_state is None and output_final_state is True, "changed delta contract")
        used.append("delta")
        return delta(*args, initial_state=state, output_final_state=True, **kwargs)

    try:
        gdn.causal_conv1d_fn, gdn.chunk_gated_delta_rule = convolve, recurrent
        yield
        check(used == ["conv", "delta"], "incomplete state update")
    finally:
        gdn.causal_conv1d_fn, gdn.chunk_gated_delta_rule = conv, delta


def advance(net, inputs, cache, *, use_cache):
    """Run one text block. Fresh prefill and incremental one-token decode are unmodified."""
    seen = 0 if cache is None else cache.get_seq_length()
    with ExitStack() as active:
        if cache is not None and inputs.shape[1] > 1:
            for layer in net.layers:
                if layer.layer_type == "linear_attention":
                    active.enter_context(_continue_gdn(layer.linear_attn, cache))
        out = net(input_ids=inputs, past_key_values=cache, use_cache=use_cache)
    if use_cache:
        state = out.past_key_values
        complete(state is not None, "empty cache")
        for i, layer in enumerate(net.layers):
            if layer.layer_type == "linear_attention":
                complete(
                    state.conv_states[i] is not None and state.recurrent_states[i] is not None,
                    "partial GDN cache",
                )
            else:
                complete(
                    state.key_cache[i] is not None
                    and state.value_cache[i] is not None
                    and state.key_cache[i].shape[-2]
                    == state.value_cache[i].shape[-2]
                    == seen + inputs.shape[1],
                    "partial KV cache",
                )
    return out.last_hidden_state[0], out.past_key_values


def kv_bytes(cfg, positions):
    """Resident BF16 K and V only, excluding temporaries and recurrent state."""
    return (
        4
        * positions
        * cfg.num_key_value_heads
        * cfg.head_dim
        * cfg.layer_types.count("full_attention")
    )


def _assign_text(net, folder, shards, device):
    from safetensors import safe_open

    cfg = net.config
    head, weights = None, {}
    for name in shards:
        with safe_open(Path(folder) / name, framework="pt", device="cpu") as f:
            for key in f.keys():
                if key.startswith("model.language_model."):
                    weights[key.removeprefix("model.language_model.")] = f.get_tensor(key).to(
                        device
                    )
                elif key == "lm_head.weight":
                    head = f.get_tensor(key).to(device)
    net.load_state_dict(weights, strict=True, assign=True)
    if cfg.tie_word_embeddings:
        check(head is None, "unexpected duplicate projection")
        head = net.embed_tokens.weight
    check(
        head is not None
        and head.shape == (cfg.vocab_size, cfg.hidden_size)
        and head.dtype == torch.bfloat16,
        "invalid projection",
    )
    return head


def load_verified(folder, model, cap, positions):
    """Caller verifies the immutable local snapshot immediately before loading."""
    from packaging.version import Version
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5TextModel,
        Qwen3_5TextRotaryEmbedding,
    )

    check(version("transformers") == "5.3.0", "unreviewed cache implementation")
    check(Version(version("flash-attn")) >= Version("2.1.0"), "need lower-right causal alignment")
    device = torch.device("cuda", torch.cuda.current_device())
    cfg = Qwen3_5Config.from_pretrained(folder, local_files_only=True).text_config
    check(
        cfg.max_position_embeddings == NATIVE and cfg.rope_parameters == rope(NATIVE),
        "wrong native configuration",
    )
    cfg.max_position_embeddings = cap
    cfg.rope_parameters = rope(cap)
    cfg._attn_implementation = "flash_attention_2"
    cfg.dtype = torch.bfloat16
    check(cfg.vocab_size == 248320, "wrong text vocabulary")
    shards = manifest(PRIMARY)["shards"] if model == PRIMARY else SHARDS
    with torch.device("meta"):
        net = Qwen3_5TextModel(cfg)
    resident = kv_bytes(cfg, positions)
    required = resident + sum(p.numel() * 2 for p in net.parameters())
    if not cfg.tie_word_embeddings:
        required += 2 * cfg.hidden_size * cfg.vocab_size
    if torch.cuda.mem_get_info(device)[0] < required:
        raise torch.cuda.OutOfMemoryError("resident weight and KV lower bound")

    head = _assign_text(net, folder, shards, device)
    net.rotary_emb = Qwen3_5TextRotaryEmbedding(cfg, device=device)
    check(all(p.device == device for p in (*net.parameters(), *net.buffers())), "incomplete load")
    rot = net.rotary_emb
    check(
        net.config._attn_implementation == "flash_attention_2"
        and rot.max_seq_len_cached == cap
        and rot.rope_type == rope(cap)["rope_type"]
        and rot.config.rope_parameters == rope(cap)
        and rot.inv_freq.isfinite().all().item(),
        "effective runtime mismatch",
    )
    settings = dict(
        positions=cap,
        rope=rot.config.rope_parameters,
        scale=rot.attention_scaling,
        kv_bytes=resident,
        vocabulary=cfg.vocab_size,
        assigned=snapshot.CANDIDATE if model == PRIMARY else snapshot.ASSIGNED,
    )
    return net.eval(), head, settings
