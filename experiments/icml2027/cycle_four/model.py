"""Single-read cycle-three controls and matched residual second reads."""

from dataclasses import asdict, dataclass

from cycle_three import model as previous

from .reader import ResidualReader

ARMS = ("F1", "F2", "H1", "H2")


@dataclass(frozen=True)
class ResidualConfig(previous.Config):
    # Bind the update rule to the checkpoint even though weight shapes are unchanged.
    correction_logit: float = -3.0

    def __post_init__(self):
        super().__post_init__()
        if (
            self.rounds != 2
            or self.query_mode != "evolving"
            or self.teacher_supervision
            or not self.alignment
            or self.correction_logit != -3.0
        ):
            raise ValueError("expected an aligned deterministic two-read correction")


def preset(arm, size="200m"):
    if arm not in ARMS:
        raise ValueError("expected F1, F2, H1 or H2")
    cfg = previous.preset(arm, size)
    return cfg if cfg.rounds == 1 else ResidualConfig(**asdict(cfg))


def make(arm, size="200m"):
    cfg = preset(arm, size)
    model = previous.Model(cfg)
    if isinstance(cfg, ResidualConfig):
        model.refiner = ResidualReader(model.refiner)
    return model.float()
