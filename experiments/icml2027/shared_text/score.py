"""Teacher-forced causal scoring without a chat template or cached continuation."""

from importlib.metadata import version
import sys

import torch

from evaluation.development import score_suffix
from iterative import comparison
from qwen4b import BASE, PRIMARY, manifest, verify_snapshot
from reference_probe.runtime import _assign_text

from . import check, verify, report, TARGET
from .bounded import Groups, project


def reference(folder, model):
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5TextModel,
        Qwen3_5TextRotaryEmbedding,
    )

    check(model in (comparison.MODEL, PRIMARY, BASE), "unknown model")
    check(version("transformers") == "5.3.0", "unreviewed transformers")
    untied = model == comparison.MODEL
    if untied:
        info = comparison.verify_snapshot(folder)
        shards = comparison.SHARDS
    else:
        info = verify_snapshot(folder, model)
        shards = manifest(model)["shards"]
    cfg = Qwen3_5Config.from_pretrained(folder, local_files_only=True).text_config
    check(
        cfg.max_position_embeddings == comparison.NATIVE
        and cfg.rope_parameters == comparison.rope(comparison.NATIVE)
        and cfg.vocab_size == 248320
        and cfg.tie_word_embeddings is (not untied),
        "unreviewed reference configuration",
    )
    cfg._attn_implementation = "sdpa"
    with torch.device("meta"):
        net = Qwen3_5TextModel(cfg)
    head = _assign_text(net, folder, shards, torch.device("cpu"))
    net.rotary_emb = Qwen3_5TextRotaryEmbedding(cfg)
    num = sum(t.numel() for t in net.parameters()) + (head.numel() if untied else 0)
    # Both released text paths keep small Gated DeltaNet decay and norm
    # parameters in FP32. Preserve the checkpoint precision exactly.
    stable = {
        f"layers.{i}.linear_attn.{suffix}"
        for i, kind in enumerate(cfg.layer_types)
        if kind == "linear_attention"
        for suffix in ("A_log", "norm.weight")
    }
    fp32 = {name for name, p in net.named_parameters() if p.dtype == torch.float32}
    check(
        num == (8953803264 if untied else 4205751296)
        and all(
            p.device.type == "cpu" for p in (*net.parameters(), *net.buffers(), head)
        )
        and len(stable) == 48
        and fp32 == stable
        and sum(p.numel() for p in net.parameters() if p.dtype == torch.float32) == 3840
        and all(p.dtype in (torch.bfloat16, torch.float32) for p in net.parameters())
        and (head.data_ptr() != net.embed_tokens.weight.data_ptr()) == untied
        and net.config._attn_implementation == "sdpa",
        "incomplete reference load",
    )
    info.update(
        text_parameters=num,
        fp32_parameters=3840,
        projection="untied" if untied else "tied",
        transformers=version("transformers"),
    )
    return net.eval(), head, info


def progress(n):
    print(n, "documents scored", file=sys.stderr, flush=True)


@torch.inference_mode()
def score_one(net, head, seq):
    x = torch.tensor([seq], dtype=torch.long)
    with Groups() as groups:
        hidden = net(input_ids=x, use_cache=False).last_hidden_state[
            0, -TARGET - 1 : -1
        ]
    check(
        groups.calls == net.config.layer_types.count("full_attention"), "missing SDPA"
    )
    return project(hidden, head, x[0, -TARGET:])


@torch.inference_mode()
def score_reference(subset, folder, model):
    verify(subset)
    net, head, info = reference(folder, model)
    print("verified weights and output projection", file=sys.stderr, flush=True)
    rows = []
    for meta, seq in subset:
        rows.append((meta, score_one(net, head, seq)))
        progress(len(rows))
    return dict(**info, backend="sdpa-per-kv-head", **report(rows))


@torch.inference_mode()
def score_reader(subset, path, expected):
    from distant_sums.reader import load

    verify(subset)
    net, identity = load(path, expected, 16384)
    check(
        identity["cycle"] == 4 and net.cfg.decoder == "ar",
        "not a cycle-four causal reader",
    )
    rows, disabled = [], []
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        for meta, seq in subset:
            score = score_suffix(
                net, torch.tensor([seq], dtype=torch.long), head_off=True
            )[0]
            rows.append((meta, score["nll"]))
            disabled.append((meta, score["head_off_nll"]))
            progress(len(rows))
    return dict(
        identity=identity,
        text_parameters=sum(p.numel() for p in net.parameters()),
        copy_off=report(disabled),
        **report(rows),
    )
