"""Optional offline integration check with a randomly initialized miniature model."""

from importlib.metadata import version
import json
import os

import torch

from laland.hl_reference import Reference
from .profile import Paired
from reference_audit.snapshot import check


def tiny():
    # Only the Python implementation is needed. Do not resolve any model identifiers.
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeConfig
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
        Qwen3_5MoeForConditionalGeneration,
    )

    text = dict(
        vocab_size=80,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        max_position_embeddings=128,
        layer_types=["linear_attention", "full_attention"],
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        num_experts=4,
        num_experts_per_tok=2,
        pad_token_id=0,
        eos_token_id=0,
        bos_token_id=1,
        rope_parameters=dict(
            rope_type="default",
            rope_theta=10000.0,
            partial_rotary_factor=1.0,
            mrope_section=[3, 3, 2],
        ),
    )
    vision = dict(
        depth=1,
        hidden_size=16,
        intermediate_size=32,
        num_heads=2,
        patch_size=2,
        temporal_patch_size=1,
        out_hidden_size=32,
        num_position_embeddings=16,
    )
    config = Qwen3_5MoeConfig(
        text_config=text,
        vision_config=vision,
        image_token_id=76,
        video_token_id=77,
        vision_start_token_id=78,
        vision_end_token_id=79,
    )
    return Qwen3_5MoeForConditionalGeneration(config).eval()


@torch.inference_mode()
def check_integration():
    check(
        os.environ.get("HF_HUB_OFFLINE") == "1"
        and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        and torch.get_num_threads() == 1
        and torch.get_default_device().type == "cpu"
        and not torch.cuda.is_initialized(),
        "offline, CPU only, one thread required",
    )
    check(version("transformers") == "5.3.0", "use the tested generation implementation")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(4917)
        model = tiny()
        check(all(p.device.type == "cpu" for p in model.parameters()), "non-CPU parameter")
        counter = 0
        observations = []
        for precision in (torch.float32, torch.bfloat16):
            model.to(dtype=precision)
            ref = Reference(model, 64)
            driver = Paired(ref)
            for size in (1, 8):
                for width, limit in ((5, 1), (17, 6)):
                    tokens = [
                        [1 + (11 * j + 3 * i) % 61 for i in range(width)] for j in range(size)
                    ]
                    y = driver.generate(tokens, limit, 0, None, 0)
                    record = driver.records[-1]
                    check(
                        len(y) == size
                        and all(
                            1 <= len(z) <= limit and all(type(i) is int and 0 <= i < 64 for i in z)
                            for z in y
                        )
                        and record.slots == max(map(len, y)) * size
                        and record.batch == size
                        and record.prompt == width
                        and record.observed >= record.first > 0,
                        "invalid integration observation",
                    )
                    # A separate ordinary call tests the original instance dispatcher.
                    check(ref.generate(tokens, limit, 0, None, 0) == y, "ordinary decoder mismatch")
                    observations.append(
                        dict(
                            dtype=str(precision),
                            batch=size,
                            width=width,
                            limit=limit,
                            steps=record.slots // size,
                        )
                    )
                    counter += size
        return dict(
            software=version("transformers"),
            torch=str(torch.__version__),
            fixture=True,
            model=type(model).__name__,
            device="cpu",
            parameters=sum(p.numel() for p in model.parameters()),
            text_ids=64,
            physical_rows=80,
            comparisons=len(observations),
            requests=counter,
            observed_and_both_controls_equal=True,
            checks=observations,
            hardware_qualified=False,
        )


if __name__ == "__main__":
    print(json.dumps(check_integration(), sort_keys=True, allow_nan=False, indent=2))
