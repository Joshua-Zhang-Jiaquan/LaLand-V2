"""Native, output-only and whole-reader conversion accounting on synthetic CPU streams."""

from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten

import architecture
from architecture import build_model, preset
from evaluation import inference
import model as block
from resource_audit import budget, reuse

from .replica import Layout, _members, prepared


class Casts(TorchDispatchMode):
    """Count explicit FP32-to-BF16 outputs by the storage of their input tensor."""

    def __init__(self, m):
        super().__init__()
        self.leaves = {p.untyped_storage().data_ptr(): k for k, p in m.named_parameters()}
        self.stats = Counter(weight_cast_values=0, table_casts=0, other_cast_values=0)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if (
            func in (torch.ops.aten.to.dtype, torch.ops.aten._to_copy.default)
            and args[0].dtype == torch.float32
            and out.dtype == torch.bfloat16
        ):
            key = self.leaves.get(args[0].untyped_storage().data_ptr())
            self.stats["weight_cast_values" if key else "other_cast_values"] += out.numel()
            self.stats["table_casts"] += int(key == "table.weight")
        return out


def require(ok, why):
    if not ok:
        raise AssertionError(why)


def same(x, y):
    """Compare every returned tensor bit, including signed zero."""
    left, l = tree_flatten(x)
    right, r = tree_flatten(y)
    require(l == r, "structure")
    for a, b in zip(left, right, strict=True):
        if torch.is_tensor(a):
            require(a.shape == b.shape and a.dtype == b.dtype, "dtype or shape")

            def bits(t):
                return t.contiguous().reshape(-1).view(torch.uint8)

            require(torch.equal(bits(a), bits(b)), "tensor bits")
        else:
            require(a == b, "non-tensor value")


def meta_layout(cfg):
    """Use only shapes from the unmodified constructor. No production arrays allocated."""
    with torch.device("meta"):
        native = build_model(cfg).eval()
    eligible = kept = params = buffers = 0
    seen = set()
    for key, t in _members(native):
        require(
            (t.is_meta or (key[1] == "target_basis" and cfg.name == "tiny"))
            and t.dtype == torch.float32,
            "source metadata",
        )
        if id(t) in seen:
            continue
        seen.add(id(t))
        params += int(not key[-1])
        buffers += int(key[-1])
        eligible += t.numel() * key[-2]
        kept += t.numel() * (not key[-2])
    return Layout(4 * (eligible + kept), 2 * eligible + 4 * kept, eligible, kept, params, buffers)


def extrapolation(size, decoder):
    c = preset(
        size, memory="gated", retrieval="lexical", supervision="none", copy_dim=64, decoder=decoder
    )
    layout = meta_layout(c)
    # Include eager output-only preparation even if the standalone prefill never scores.
    cache = 2 * c.embed_width * (c.d_model + c.text_vocab)
    out = {}
    for name, n, s in (
        ("prefill_4096", 4096, 0),
        ("request_16k", 16128, 256),
        ("request_524k", 524032, 256),
        ("short_decode", 128, 32),
    ):
        a = budget.account(c, n, s)
        out[name] = dict(
            native_cast_bytes=a["bf16_cast_output_bytes"],
            output_only_cast_bytes=a["bf16_cast_output_bytes"]
            - 2 * a["output_cast_values"]
            + cache,
            replica_cast_bytes=layout.prepared_bf16_values * 2,
            output_only_extra_storage_bytes=cache,
            vocabulary_macs=a["vocab_macs"],
        )
    # A single strict score with empty history. No decoder commit or prompt.
    query = budget.account(c, 0, 32, "strict")
    require(query["commits"] == 0 and query["table_casts"] == 32, "strict geometry")
    out["one_score"] = dict(
        native_cast_bytes=query["bf16_cast_output_bytes"] // 32,
        output_only_cast_bytes=query["bf16_cast_output_bytes"] // 32,
        replica_cast_bytes=layout.prepared_bf16_values * 2,
        output_only_extra_storage_bytes=query["projection_cache_bytes"],
        vocabulary_macs=query["vocab_macs"] // 32,
    )
    return dict(layout=asdict(layout), scenarios=out)


def stream(m, prompt, seed, blocks):
    ctx = inference.prefill(m, prompt, seed)
    results = [ctx.state]
    for j in range(blocks):
        first, tokens, pages, diag, state = inference.read(m, ctx, generate=True)
        results.append((first, tokens, pages, diag, state))
        ctx = inference.Context(
            state,
            tokens[:, :0],
            tuple((s + (j + 1) * 1000003) % (2**32) for s in seed),
            ctx.length + 32,
        )
    return results


def trace(cfg, *, b=2, n=96, blocks=2):
    require(cfg.name == "tiny" and cfg.vocab_size <= 1024 and cfg.d_model <= 64, "tiny trace only")
    torch.manual_seed(723)
    native = build_model(cfg).eval()
    prompt = torch.randint(0, cfg.text_vocab, (b, n))
    seeds = tuple(731 + i * 137 for i in range(b))
    analytic = budget.account(cfg, n, 32 * blocks, batch=b)
    meta = meta_layout(cfg)
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        rng = torch.get_rng_state()
        with Casts(native) as orig:
            expected = stream(native, prompt, seeds, blocks)
        with Casts(native) as small:
            only = reuse.ProjectionCache(native)
            old = stream(only, prompt, seeds, blocks)
        with Casts(native) as init:
            with prepared(native) as reader:
                layout = reader.layout
                with Casts(reader._replica) as residual:
                    actual = stream(reader, prompt, seeds, blocks)
        same(expected, old)
        same(expected, actual)
        same(rng, torch.get_rng_state())
    require(meta == layout, "physical storage layout")
    require(orig.stats["weight_cast_values"] == analytic["weight_cast_values"], "native casts")
    require(
        small.stats["weight_cast_values"]
        == analytic["weight_cast_values"] - analytic["avoided_bf16_cast_bytes"] // 2,
        "output-only casts",
    )
    require(init.stats["weight_cast_values"] == layout.prepared_bf16_values, "cold replica")
    require(residual.stats["weight_cast_values"] == 0, "residual weight conversion")
    input_values = b * (n + 32 * blocks + 32 * analytic["decoder_passes"]) * cfg.embed_width
    require(
        orig.stats["other_cast_values"] - residual.stats["other_cast_values"] == input_values,
        "tied embedding read conversions",
    )
    return dict(
        rows=b,
        prompt=n,
        blocks=blocks,
        layout=asdict(layout),
        native=dict(orig.stats),
        output_only=dict(small.stats),
        replica_including_preparation=dict(init.stats),
        replica_execution=dict(residual.stats),
        identical_output_and_state_bits=True,
        global_rng_preserved=True,
    )


def digest():
    paths = [Path(module.__file__) for module in (block, inference, budget, reuse)]
    paths.extend(sorted(Path(architecture.__file__).parent.glob("*.py")))
    h = hashlib.sha256()
    for file in paths:
        h.update(file.name.encode() + b"\x00" + hashlib.sha256(file.read_bytes()).digest())
    return h.hexdigest()


def receipt():
    require(
        digest() == "da7803fa9fd4885b4364f9bc379a87511582fe64a5857616b0b553aab6cc271b",
        "frozen reader and calculation source identity",
    )
    tiny = {}
    for route, dec, mem, mode in (
        ("lexical", "diffusion", "gated", "none"),
        ("indexed", "ar", "forget", "diffusion"),
        ("exhaustive", "ar", "write", "none"),
        ("lexical", "diffusion", "additive", "deterministic"),
    ):
        cfg = preset(
            "tiny",
            decoder=dec,
            memory=mem,
            retrieval=route,
            copy_dim=64,
            supervision="none",
            location="local" if mode == "none" else "persistent",
            rounds=1 if mode == "none" else 2,
            refinement=mode,
        )
        tiny["_".join((route, dec, mem, mode))] = trace(cfg)
    shapes = {
        f"{size}_{decoder}": extrapolation(size, decoder)
        for size in ("200m", "1b")
        for decoder in ("ar", "diffusion")
    }
    return dict(source_sha256=digest(), cpu_tiny=tiny, metadata_only=shapes)


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(receipt(), sort_keys=True, indent=2))
