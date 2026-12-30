"""Verify a local snapshot and the text rotary layer. No benchmark or checkpoint execution."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import torch
import transformers
from safetensors import safe_open
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextRotaryEmbedding

from iterative.comparison import NATIVE, EXTENDED, SHARDS, rope, verify_snapshot


def tensors(folder):
    index = json.loads((folder / "model.safetensors.index.json").read_bytes())
    seen = {}
    counts = Counter()
    size = 0
    for name in SHARDS:
        with (folder / name).open("rb") as handle:
            n = int.from_bytes(handle.read(8), "little")
            headers = json.loads(handle.read(n))
        with safe_open(folder / name, framework="pt", device="cpu") as weights:
            for key in weights.keys():
                view = weights.get_slice(key)
                shape, dtype = view.get_shape(), view.get_dtype()
                start, end = headers[key]["data_offsets"]
                elements = math.prod(shape)
                if (
                    key in seen
                    or shape != headers[key]["shape"]
                    or min(shape) <= 0
                    or end - start != elements * {"BF16": 2, "F32": 4}[dtype]
                ):
                    raise ValueError("invalid tensor header")
                counts[dtype] += elements
                size += end - start
                seen[key] = name
    if seen != index["weight_map"] or size != index["metadata"]["total_size"]:
        raise ValueError("tensor inventory differs from the index")
    return dict(
        verified_shards=len(SHARDS),
        tensors=len(seen),
        tensor_bytes=size,
        shard_bytes=sum(x["size"] for x in SHARDS.values()),
        storage_elements=counts,
    )


@torch.inference_mode()
def rotary(folder, cap):
    cfg = Qwen3_5Config.from_pretrained(folder, local_files_only=True).text_config
    cfg.rope_parameters = rope(cap)
    cfg.max_position_embeddings = cap
    layer = Qwen3_5TextRotaryEmbedding(cfg)
    if layer.rope_type != cfg.rope_parameters["rope_type"]:
        raise ValueError("wrong rotary mode")
    worst = 0.0
    for offset in range(0, cap, 8192):
        ids = torch.arange(offset, offset + 8192)[None]
        x = torch.zeros(1, 1, cfg.hidden_size)
        cosine, sine = layer(x, ids)
        if not (cosine.isfinite().all() and sine.isfinite().all()):
            raise ValueError("nonfinite position")
        error = (cosine.square() + sine.square() - layer.attention_scaling**2).abs().max()
        worst = max(worst, float(error))
        for actual, expected in zip(layer(x, ids[:, -1:]), (cosine, sine), strict=True):
            torch.testing.assert_close(actual, expected[:, -1:], rtol=0, atol=1e-6)
    if worst > 1e-5:
        raise ValueError("incorrect rotation norm")
    return dict(
        positions=cap,
        mode=layer.rope_type,
        scale=layer.attention_scaling,
        max_squared_norm_error=worst,
        inv_freq=layer.inv_freq.clone(),
    )


def audit(folder):
    receipt = verify_snapshot(folder)
    receipt.update(tensors(folder))
    native, extended = [rotary(folder, n) for n in (NATIVE, EXTENDED)]
    if torch.equal(native.pop("inv_freq"), extended.pop("inv_freq")):
        raise ValueError("no frequency change for YaRN")
    receipt.update(
        rotary_cpu=dict(transformers=transformers.__version__, native=native, extended=extended),
        native_validated=False,
        yarn_validated=False,
    )
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(audit(parser.parse_args().folder), sort_keys=True, indent=2))
