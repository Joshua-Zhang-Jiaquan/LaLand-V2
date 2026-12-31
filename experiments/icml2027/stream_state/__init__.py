"""Local streamed-row controls for predictive states. No trainer entry point."""

from types import SimpleNamespace

from confirmation_training.binding import bind
from state_loop import model
from stream_c4 import CLASSES, MODES, row_scope
from stream_cast.candidate import require

__all__ = ["MODES", "make", "row_scope"]


def make(arm, mode="native", size="tiny"):
    """Use one row_scope for the forward and entire backward of each streamed row."""
    require(arm in model.ARMS and mode in MODES, "invalid state reader or stream control")
    if mode == "native":
        return model.make(arm, size)
    # Only the aligned model constructor changes. Keep native preset creation,
    # initialization order, StateReader installation and teacher supervision.
    create = bind(model.make, aligned=SimpleNamespace(Model=CLASSES[mode]))
    return create(arm, size)
