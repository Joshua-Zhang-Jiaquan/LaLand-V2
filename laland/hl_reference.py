"""Optional offline Qwen reference for the locked text-only panel."""

import argparse
from pathlib import Path

import torch

from .data import checksum
from .hl_checkpoint import publish
from .hl_config import digest
from .hl_panel import panel


class Reference:
    def __init__(self, model):
        self.model = model.eval()
        self.device = model.get_input_embeddings().weight.device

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
    files = sorted(args.snapshot.glob("*.safetensors"))
    if not files or not torch.cuda.is_available():
        raise ValueError("Use a pinned local GPU snapshot")
    name = "Qwen/Qwen3.5-35B-A3B" + ("-Base" if args.track == "base" else "")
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
        result = panel(Reference(cfg), tok, args.cases, args.track, args.batch)
    for row in result["items"]:
        row["gpu_seconds"] *= len(devices)
    result["hardware"].update(
        gpus=len(devices), backend=str(getattr(cfg.config, "_attn_implementation", None))
    )
    result.update(
        model=name,
        revision=args.revision,
        fixture=False,
        suite="panel",
        checkpoint=digest(
            {
                f.name: checksum(f)
                for f in files + [args.snapshot / "config.json", args.snapshot / "tokenizer.json"]
            }
        ),
    )
    publish(args.out, result)


if __name__ == "__main__":
    main()
