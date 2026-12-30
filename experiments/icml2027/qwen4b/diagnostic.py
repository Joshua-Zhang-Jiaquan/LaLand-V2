"""Small unsealed smoke comparison on identical 4096-token byte strings."""

import math
import torch
from tokenizers import Tokenizer

from cycle_two import layout
from evaluation.long_context import digest
from reference_audit import snapshot
from . import manifest, check

WIDTH = 4096
COUNT = 4
TARGET = 256


def cases(pilot, primary, base):
    paths = [
        primary / "tokenizer.json",
        base / "tokenizer.json",
        pilot.parent / "hl-next16/raw/tokenizer.json",
    ]
    for path, expected in zip(paths, [snapshot.NEX, snapshot.REFERENCE, snapshot.NEX], strict=True):
        check(snapshot.checksum(path) == expected, "wrong tokenizer")
    encoders = [Tokenizer.from_file(str(p)) for p in paths[:2]]
    docs = layout._documents(pilot)
    for d, domain in enumerate(layout.dev.DOMAINS):
        count = 0
        for i, doc in enumerate(docs[d]):
            seq = doc[-WIDTH:].tolist()
            if min(seq) < 0 or max(seq) >= 248044:
                continue
            prefix, answer = seq[:-TARGET], seq[-TARGET:]
            a, b = [encoders[0].decode(t, skip_special_tokens=False) for t in (prefix, answer)]
            if "\ufffd" in a + b or not a or not b:
                continue
            parts = [(a, prefix), (b, answer), (a + b, seq)]
            if not all(
                tok.encode(s, add_special_tokens=False).ids == ids
                and tok.decode(ids, skip_special_tokens=False) == s
                for tok in encoders
                for s, ids in parts
            ):
                continue
            yield dict(
                domain=domain,
                id=i,
                source=layout.dev._digest(doc),
                suffix=layout.dev._digest(doc[-TARGET:]),
                nbytes=len(b.encode()),
            ), seq
            count += 1
            if count == COUNT:
                break
        check(count == COUNT, "insufficient aligned text")


def load_text(folder, model):
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5TextModel,
        Qwen3_5TextRotaryEmbedding,
    )
    from safetensors import safe_open

    cfg = Qwen3_5Config.from_pretrained(folder, local_files_only=True).text_config
    check(cfg.tie_word_embeddings, "unexpected output projection")
    cfg._attn_implementation = "sdpa"
    with torch.device("meta"):
        net = Qwen3_5TextModel(cfg)
    weights = {}
    prefix = "model.language_model."
    for shard in manifest(model)["shards"]:
        with safe_open(folder / shard, framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.startswith(prefix):
                    weights[k[len(prefix) :]] = f.get_tensor(k)
    net.load_state_dict(weights, assign=True, strict=True)
    net.rotary_emb = Qwen3_5TextRotaryEmbedding(cfg)
    check(
        not any(t.is_meta for t in list(net.parameters()) + list(net.buffers())), "missing tensors"
    )
    return net.eval()


@torch.inference_mode()
def loss(net, seq):
    x = torch.tensor([seq], dtype=torch.long)
    hidden = net(input_ids=x, use_cache=False).last_hidden_state[0, -TARGET - 1 : -1]
    terms = []
    for part, y in zip(hidden.split(32), x[0, -TARGET:].split(32), strict=True):
        logits = torch.nn.functional.linear(part, net.embed_tokens.weight)
        terms.append(torch.nn.functional.cross_entropy(logits.float(), y, reduction="none"))
    return torch.cat(terms).double().mean().item()


def summarize(rows):
    out = {}
    for domain in layout.dev.DOMAINS:
        group = [(r, nll) for r, nll in rows if r["domain"] == domain]
        check(len(group) == COUNT and all(0 < nll < math.inf for _, nll in group), "missing loss")
        size = sum(r["nbytes"] for r, _ in group)
        out[domain] = dict(
            bytes=size, bpb=sum(nll * TARGET for _, nll in group) / size / math.log(2)
        )
    return dict(
        panel=digest([r for r, _ in rows]),
        width=WIDTH,
        targets=TARGET,
        documents=len(rows),
        domains=out,
        macro_bpb=sum(x["bpb"] for x in out.values()) / len(out),
    )
