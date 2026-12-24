"""Optional offline Qwen reference for the locked text-only panel."""

import argparse
import json
from pathlib import Path

import torch

from .data import checksum
from .hl_checkpoint import publish
from .hl_config import digest
from .hl_model import text_scores
from .hl_panel import panel, reference_pin


def snapshot_digest(snapshot):
    weights = sorted(snapshot.glob("*.safetensors"))
    if not weights:
        raise ValueError("Missing local reference weights")
    files = weights + [snapshot / "config.json", snapshot / "tokenizer.json"]
    files.extend(sorted(snapshot.glob("*.safetensors.index.json")))
    if (snapshot / "generation_config.json").exists():
        files.append(snapshot / "generation_config.json")
    return digest({f.name: checksum(f) for f in files})


def verify_snapshot(snapshot, cases, track, revision):
    pin = reference_pin(json.loads(cases.read_text()).get("references"), track)
    if pin["revision"] != revision or pin["checkpoint"] != snapshot_digest(snapshot):
        raise ValueError("Reference revision or local files disagree with locked panel")
    return pin


class Reference:
    def __init__(self, model, text_vocab):
        self.model = model.eval()
        self.device = model.get_input_embeddings().weight.device
        self.text_vocab = text_vocab

    def checked_scores(self, input_ids, scores):
        text_scores(scores, self.text_vocab)
        scores[..., self.text_vocab :] = -torch.inf
        return scores

    def inputs(self, texts):
        width = max(map(len, texts))
        ids = torch.zeros(len(texts), width, dtype=torch.long, device=self.device)
        mask = torch.zeros_like(ids)
        for j, seq in enumerate(texts):
            ids[j, -len(seq) :] = torch.as_tensor(seq, device=self.device)
            mask[j, -len(seq) :] = 1
        return dict(input_ids=ids, attention_mask=mask)

    def choice_logits(self, prompts, names):
        return self.model(**self.inputs(prompts), logits_to_keep=1, use_cache=False).logits[:, -1]

    def generate(self, prompts, limit, eos, documents, seed):
        batch = self.inputs(prompts)
        start = batch["input_ids"].size(1)
        rows = self.model.generate(
            **batch,
            max_new_tokens=limit,
            do_sample=False,
            num_beams=1,
            logits_processor=[self.checked_scores],
            eos_token_id=eos,
            pad_token_id=eos,
            use_cache=True,
        )[:, start:].tolist()
        return [row[: row.index(eos) + 1] if eos in row else row for row in rows]


@torch.inference_mode()
def main():
    from tokenizers import Tokenizer
    from transformers import AutoModelForImageTextToText

    p = argparse.ArgumentParser(description=__doc__)
    for key in ["snapshot", "cases", "out"]:
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--track", choices=["base", "post"], required=True)
    p.add_argument("--batch", type=int, choices=[1, 8], required=True)
    p.add_argument("--revision", required=True)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    pin = verify_snapshot(args.snapshot, args.cases, args.track, args.revision)
    if not torch.cuda.is_available():
        raise ValueError("Use a pinned local GPU snapshot")
    tok = Tokenizer.from_file(str(args.snapshot / "tokenizer.json"))
    cfg = AutoModelForImageTextToText.from_pretrained(
        args.snapshot,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    devices = {p.device for p in cfg.parameters()}
    if any(d.type != "cuda" for d in devices):
        raise ValueError("CPU offload is outside the measured comparison")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        reference = Reference(cfg, tok.get_vocab_size(with_added_tokens=True))
        result = panel(reference, tok, args.cases, args.track, args.batch)
    for row in result["items"]:
        row["gpu_seconds"] *= len(devices)
    result["hardware"].update(
        gpus=len(devices), backend=str(getattr(cfg.config, "_attn_implementation", None))
    )
    result.update(
        model=pin["model"],
        revision=pin["revision"],
        fixture=False,
        suite="panel",
        checkpoint=pin["checkpoint"],
    )
    publish(args.out, result)


if __name__ == "__main__":
    main()
