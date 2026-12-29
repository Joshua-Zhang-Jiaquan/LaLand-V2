"""Independent parameter-matched single-pass causal controls."""

from dataclasses import dataclass, replace
import math


FAMILIES = ("dense", "window", "linear", "sparse", "hybrid")


@dataclass(frozen=True)
class ModelConfig:
    name: str = "control200"
    family: str = "dense"
    d_model: int = 640
    n_heads: int = 10
    kv_heads: int = 2
    ffn: int = 2016
    layers: int = 28
    embed_width: int = 256
    text_vocab: int = 248070
    vocab_size: int = 248320
    mask_id: int = 248319
    block_size: int = 32
    page_size: int = 16
    max_seq: int = 524288
    window: int = 1024
    tile: int = 128
    ce_chunk: int = 256
    index_seed: int = 729
    lr: float = 3e-4
    warmup_steps: int = 64
    min_lr_ratio: float = 0.1
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    rope_base: float = 10000.0
    adjusted: bool = True
    decoder: str = "ar"
    supervision: str = "none"
    refinement: str = "none"
    router_weight: float = 0.0
    teacher_dim: int = 0
    steps: int = 4

    def __post_init__(self):
        if self.family not in FAMILIES:
            raise ValueError(f"unknown control family {self.family}")
        if (
            self.decoder != "ar"
            or self.supervision != "none"
            or self.refinement != "none"
            or self.teacher_dim != 0
            or self.router_weight != 0
            or self.steps != 4
        ):
            raise ValueError("controls are single-pass AR with no router or teacher objective")
        dims = (
            self.layers,
            self.d_model,
            self.n_heads,
            self.kv_heads,
            self.ffn,
            self.embed_width,
            self.max_seq,
            self.window,
            self.tile,
            self.ce_chunk,
        )
        if any(type(n) is not int or n <= 0 for n in dims):
            raise ValueError("control dimensions must be positive integers")
        if self.n_heads % self.kv_heads or self.d_model % self.n_heads or self.dh % 2:
            raise ValueError("GQA groups and rotary dimensions must divide evenly")
        if self.block_size != 32 or self.page_size != 16 or self.max_seq % 32 or self.window < 2:
            raise ValueError(
                "aligned 32-token blocks, 16-token pages and at least two window slots"
            )
        if not 0 < self.text_vocab <= self.mask_id == self.vocab_size - 1:
            raise ValueError("invalid tied vocabulary")
        if not math.isfinite(self.rope_base) or self.rope_base <= 0:
            raise ValueError("invalid rotary base")

    @property
    def dh(self):
        return self.d_model // self.n_heads


def preset(size="200m", family="dense", **options):
    cfg = ModelConfig(family=family)
    if size == "1b":
        cfg = replace(
            cfg,
            name="control1000",
            d_model=1536,
            n_heads=24,
            kv_heads=4,
            ffn=4128,
            layers=36,
            embed_width=512,
            lr=2e-4,
        )
    elif size == "tiny":
        cfg = replace(
            cfg,
            name="control_tiny",
            d_model=32,
            n_heads=4,
            kv_heads=2,
            ffn=64,
            layers=4,
            embed_width=16,
            text_vocab=96,
            vocab_size=100,
            mask_id=99,
            max_seq=16384,
            window=64,
            tile=32,
        )
    elif size != "200m":
        raise ValueError("size must be tiny, 200m or 1b")
    return replace(cfg, **options)
