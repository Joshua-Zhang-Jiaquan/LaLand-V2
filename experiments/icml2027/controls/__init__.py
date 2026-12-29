"""Independent dense, window, recurrent, sparse and hybrid causal controls."""

from architecture.decoder import corruption as _corrupt
from .config import FAMILIES, ModelConfig, preset
from .network import Control, build_model


def corruption(ids, answers, seed, steps=4, decoder="ar"):
    if decoder != "ar":
        raise ValueError("all standard controls use AR targets")
    return _corrupt(ids, answers, seed, steps, decoder)


__all__ = ["FAMILIES", "ModelConfig", "Control", "build_model", "corruption", "preset"]
