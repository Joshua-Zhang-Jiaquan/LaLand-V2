"""Use generated IDs, a counting cache, and an optional miniature random model only."""

from importlib.metadata import version
from types import SimpleNamespace as Bag

import pytest
import reference_probe as probe
import torch
from reference_probe import runtime


class Fake:
    layers = []

    def __init__(self, error=None):
        self.calls = []
        self.error = error

    def __call__(self, input_ids, past_key_values, use_cache):
        old = past_key_values
        start = old.get_seq_length() if old else 0
        self.calls.append((start, input_ids.shape[1], use_cache))
        end = start + input_ids.shape[1]
        total = input_ids.cumsum(1) + (old.total if old else 0)
        x = torch.stack([total % 11, torch.ones_like(total)], -1).float()
        if self.error == "nan":
            x[0, 7] = float("nan")
        if self.error == "bad-tail" and input_ids.shape[1] == 1:
            x[0, 0] = -100
        if self.error == "short":
            end -= 1
        cache = Bag(total=total[0, -1].item(), get_seq_length=lambda: end) if use_cache else None
        return Bag(last_hidden_state=x, past_key_values=cache)


HEAD = torch.arange(32).reshape(16, 2).float() / 16


def test_streams_and_chunks():
    for length in (4096, 4609, *probe.TIERS):
        for chunk, decode in [(probe.CACHED, probe.DECODE), (probe.FRESH, 0)]:
            counts = list(probe.sizes(length, chunk, decode))
            assert sum(counts) == length and max(counts) <= chunk
            assert all(n >= 4 for n in counts[: len(counts) - decode])
            assert counts.count(1) == decode
    ids = probe.synthetic(probe.NATIVE, 4096)
    assert ids.min() >= 256 and ids.max() < 66000
    assert not ids.equal(probe.synthetic(probe.EXTENDED, 4096))
    assert ids.equal(probe.synthetic(probe.NATIVE, 8192)[:4096])
    for cap, n in [(123, 4096), (probe.NATIVE, probe.NATIVE + 1), (probe.EXTENDED, True)]:
        with pytest.raises(ValueError):
            probe.synthetic(cap, n)


def test_grids_and_output_tiles(monkeypatch):
    fake = Fake()
    widths = []
    linear = probe.F.linear

    def log_width(x, W):
        widths.append(len(x))
        return linear(x, W)

    monkeypatch.setattr(probe.F, "linear", log_width)
    ids = probe.synthetic(probe.NATIVE, 4096)
    assert probe.parity(probe.compare(fake, HEAD, ids, 12))
    assert fake.calls == [
        (0, 2048, True),
        (2048, 2046, True),
        (4094, 1, True),
        (4095, 1, True),
        (0, 1536, True),
        (1536, 1536, True),
        (3072, 1024, True),
    ]
    assert max(widths) == 128 and sum(widths) == 8192
    assert probe.parity(probe.compare(fake, HEAD, ids[: probe.SMOKE], 12))
    assert fake.calls[-1] == (0, 258, False)


def test_numerical_failures():
    ids = probe.synthetic(probe.NATIVE, 4096)
    with pytest.raises(ValueError, match="non-finite"):
        probe.compare(Fake("nan"), HEAD, ids, 12)
    with pytest.raises(ValueError, match="truncated"):
        probe.compare(Fake("short"), HEAD, ids, 12)
    with pytest.raises(ValueError, match="degenerate"):
        probe.compare(Fake(), torch.zeros_like(HEAD), ids, 12)
    assert not probe.parity(probe.compare(Fake("bad-tail"), HEAD, ids, 12))


def _tiny(monkeypatch, cap):
    pytest.importorskip("transformers")
    if version("transformers") != "5.3.0":
        pytest.skip("fixture targets Transformers 5.3.0")
    from transformers.models.qwen3_5 import modeling_qwen3_5 as m
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

    for op in [
        "FusedRMSNormGated",
        "causal_conv1d_fn",
        "causal_conv1d_update",
        "chunk_gated_delta_rule",
        "fused_recurrent_gated_delta_rule",
    ]:
        monkeypatch.setattr(m, op, None)
    cfg = Qwen3_5TextConfig(
        vocab_size=96,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        intermediate_size=64,
        head_dim=16,
        max_position_embeddings=cap,
        layer_types=["linear_attention", "full_attention"],
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        rope_parameters=dict(runtime.rope(cap), partial_rotary_factor=1.0, mrope_section=[3, 3, 2]),
    )
    cfg._attn_implementation = "sdpa"
    assert runtime.kv_bytes(cfg, 4096) == 4 * 4096 * 16
    return m.Qwen3_5TextModel(cfg).eval()


@pytest.mark.parametrize("cap", probe.TIERS)
@torch.inference_mode()
def test_miniature_cache_against_uninterrupted(monkeypatch, cap):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(3)
        net = _tiny(monkeypatch, cap)
        ids = torch.randint(1, 90, (4096,))
    gdn = net.layers[0].linear_attn
    initial = gdn.causal_conv1d_fn, gdn.chunk_gated_delta_rule
    h, cache = runtime.advance(net, ids[:128][None], None, use_cache=True)
    more, cache = runtime.advance(net, ids[128:256][None], cache, use_cache=True)
    one, _ = runtime.advance(net, ids[256:257][None], cache, use_cache=True)
    fresh, _ = runtime.advance(net, ids[:257][None], None, use_cache=False)
    torch.testing.assert_close(torch.cat([h, more, one]), fresh, rtol=2e-5, atol=4e-6)
    # Omitting the adapter reproduces a cache reset in the pinned multi-token path.
    first = net(input_ids=ids[:128][None], use_cache=True)
    reset = net(
        input_ids=ids[128:256][None], past_key_values=first.past_key_values, use_cache=True
    ).last_hidden_state[0]
    assert (reset - more).abs().max() > 1e-3
    assert initial == (gdn.causal_conv1d_fn, gdn.chunk_gated_delta_rule)
    for dtype in (torch.float32, torch.bfloat16):
        net.to(dtype)
        for n in (probe.SMOKE, 4096):
            assert probe.parity(probe.compare(net, net.embed_tokens.weight, ids[:n], 90))


def test_restore_on_exception():
    gdn = Bag(layer_idx=0, causal_conv1d_fn=None, chunk_gated_delta_rule=object())
    old = gdn.chunk_gated_delta_rule
    with pytest.raises(RuntimeError):
        with runtime._continue_gdn(gdn, Bag(conv_states=[1], recurrent_states=[1])):
            raise RuntimeError()
    assert gdn.causal_conv1d_fn is None and gdn.chunk_gated_delta_rule is old


@pytest.mark.parametrize("tied", [True, False])
def test_projection_binding(tmp_path, tied):
    save_file = pytest.importorskip("safetensors.torch").save_file

    net = torch.nn.Module()
    net.config = Bag(vocab_size=16, hidden_size=2, tie_word_embeddings=tied)
    net.embed_tokens = torch.nn.Embedding(16, 2, device="meta")
    first = {
        "model.language_model.embed_tokens.weight": HEAD.bfloat16(),
        "model.visual.extra": torch.ones(1),
    }
    save_file(first, tmp_path / "a.safetensors")
    save_file({"lm_head.weight": -HEAD.bfloat16()}, tmp_path / "b.safetensors")
    files = ["a.safetensors", "b.safetensors"]
    head = runtime._assign_text(net, tmp_path, files[:1] if tied else files, "cpu")
    assert head.equal((HEAD if tied else -HEAD).bfloat16())
    assert tied == (net.embed_tokens.weight.data_ptr() == head.data_ptr())
    with pytest.raises(ValueError):
        runtime._assign_text(net, tmp_path, files if tied else files[:1], "cpu")
    with pytest.raises(RuntimeError):
        runtime._assign_text(net, tmp_path, files[1:], "cpu")


def test_fused_convolution_contract():
    # Exercise the fused-kernel call signature with an ordinary CPU oracle.
    x = torch.arange(24).view(1, 2, 12).float() / 20
    weight = torch.arange(8).view(2, 4).float() / 8

    def kernel(*, x, weight, bias, activation, seq_idx):
        assert bias is None and seq_idx is None and activation == "silu"
        return probe.F.silu(probe.F.conv1d(probe.F.pad(x, (3, 0)), weight[:, None], groups=2))

    def delta(*, initial_state, output_final_state):
        assert output_final_state and initial_state == 5

    gdn = Bag(layer_idx=0, causal_conv1d_fn=kernel, chunk_gated_delta_rule=delta)
    cache = Bag(conv_states=[x[..., 2:6]], recurrent_states=[5])
    cfg = dict(weight=weight, bias=None, activation="silu", seq_idx=None)
    with runtime._continue_gdn(gdn, cache):
        cache.conv_states[0] = None
        actual = gdn.causal_conv1d_fn(x=x[..., 6:], **cfg)
        gdn.chunk_gated_delta_rule(initial_state=None, output_final_state=True)
    torch.testing.assert_close(actual, kernel(x=x, **cfg)[..., 6:])
    assert cache.conv_states[0].equal(x[..., -4:])
