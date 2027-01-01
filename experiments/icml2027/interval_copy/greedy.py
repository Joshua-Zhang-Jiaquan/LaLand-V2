"""Optional interface for both free greedy decoding and causal teacher forcing."""

from confirmation_training.binding import bind
from guard_greedy import Session as Base
from . import Reader


class Session(Base):
    """Keep the original projection, greedy tie rule and accepted-token order."""

    __init__ = bind(Base.__init__, Reader=Reader)
