"""Architecture choices for the block-200 research variants."""

from dataclasses import asdict, dataclass, replace

from model import Config as BlockConfig
from model import pilot, tiny


@dataclass(frozen=True)
class ModelConfig(BlockConfig):
    memory: str = "additive"
    retrieval: str = "exhaustive"
    correction: str = "surviving"
    supervision: str = "gain"
    refinement: str = "none"
    location: str = "local"
    rounds: int = 1
    tied: bool = True
    hierarchy: bool = True
    decoder: str = "diffusion"
    teacher_dim: int = 0
    archive: str = "device"
    index_seed: int = 729
    resident_pages: int = 16
    latent_width: int = 0
    copy_dim: int = 0

    def __post_init__(self):
        super().__post_init__()
        choices = {
            "memory": ("additive", "forget", "write", "gated"),
            "retrieval": ("exhaustive", "indexed", "lexical", "recent", "none"),
            "correction": ("surviving", "uncorrected", "subtract", "evicted"),
            "supervision": ("gain", "evidence", "both", "none"),
            "refinement": ("none", "deterministic", "diffusion"),
            "location": ("local", "persistent"),
            "decoder": ("diffusion", "ar"),
            "archive": ("device", "host"),
        }
        for name, values in choices.items():
            if getattr(self, name) not in values:
                raise ValueError(f"{name} must be one of {values}")
        if self.rounds not in (1, 2, 4, 8) or self.steps != 4 or self.loops != 1:
            raise ValueError(
                "use refinement rounds 1/2/4/8, four reveal levels and one decoder pass per level"
            )
        if self.refinement == "none" and (
            self.rounds != 1 or self.location != "local" or not self.tied
        ):
            raise ValueError("single-pass arms do not accept recurrent options")
        if self.correction == "subtract" and self.memory != "additive":
            raise ValueError("subtracting an unscaled page would corrupt gated state")
        if self.resident_pages < 3 or self.resident_pages > 64:
            raise ValueError("keep 3 to 64 exact pages in the eviction control")
        if self.retrieval == "lexical":
            if self.supervision != "none":
                raise ValueError("fixed lexical retrieval requires supervision='none'")
            if self.archive != "device":
                raise ValueError("lexical reranking requires archive='device'")
            if self.max_seq > 524288 or self.text_vocab > 1 << 18:
                raise ValueError("lexical supports up to 524288 positions and 18-bit text IDs")
        if self.correction == "evicted" and self.retrieval in ("indexed", "lexical"):
            raise ValueError("eviction control ranks the bounded resident pages directly")
        if self.teacher_dim < 0 or self.latent_width < 0:
            raise ValueError("invalid projection dimension")
        if self.latent_width and self.latent_width % 2:
            raise ValueError("use an even latent dimension")
        if type(self.copy_dim) is not int or self.copy_dim not in (0, 64):
            raise ValueError("copy_dim must be integer 0 or 64")
        if self.copy_dim and self.retrieval == "none":
            raise ValueError("a copy read requires a historical sparse route")
        if type(self.hierarchy) is not bool or type(self.tied) is not bool:
            raise ValueError("hierarchy and tied are booleans")


def preset(size="200m", **options):
    """Return a serializable spec. Initial weights match the length-adjusted block pilot."""
    if size == "tiny":
        cfg = tiny(True)
    elif size == "200m":
        cfg = pilot(True)
    elif size == "1b":
        cfg = replace(
            pilot(True),
            name="hl1000",
            d_model=1536,
            n_heads=24,
            kv_heads=4,
            ffn=4096,
            body_ffn=4096,
            encoder_layers=20,
            denoiser_layers=16,
            embed_width=512,
            lr=2e-4,
        )
    else:
        raise ValueError("expected size tiny, 200m or 1b")
    return ModelConfig(**{**asdict(cfg), **options})
