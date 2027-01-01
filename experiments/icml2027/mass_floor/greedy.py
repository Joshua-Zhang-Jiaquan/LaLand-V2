"""Use the common projection and deterministic tie rule for online generation."""

from confirmation_training.binding import bind
from guard_greedy import Session as Base
from .reader import Reader


class Session(Base):
    """Only the sparse predictor changes."""

    __init__ = bind(Base.__init__, Reader=Reader)
