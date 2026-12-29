"""Place the frozen teacher projection on the student's device at construction.

The original recipe and model are identical to the seed 42 release. This
entry point changes device placement for one non-persistent tensor only.
Its digest is bound by the separate admission and checkpoint release.
"""

from contextlib import contextmanager

import torch
from torch.nn.modules.module import register_module_buffer_registration_hook

from architecture.refinement import Refinement
from .controller import require


@contextmanager
def place_basis(expected_device):
    """Scope a one-use device adapter to a single trainer process."""
    device = torch.device(expected_device)
    observed = []

    def place(module, name, value):
        if not isinstance(module, Refinement) or name != "target_basis":
            return None
        weight = module.project.weight
        rows = module.cfg.teacher_dim or module.cfg.d_model
        require(
            not observed
            and module.cfg.refinement == "diffusion"
            and weight.device == device
            and value.device.type == "cpu"
            and value.dtype == torch.float32
            and not value.requires_grad
            and tuple(value.shape) == (rows, weight.shape[0]),
            "unexpected teacher projection",
        )
        observed.append(tuple(value.shape))
        return value.to(device=device)

    handle = register_module_buffer_registration_hook(place)
    try:
        yield
        require(len(observed) == 1, "missing latent target basis")
    finally:
        handle.remove()


def main():
    import os
    from training.train import main as train

    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    with place_basis(device):
        train()


if __name__ == "__main__":
    main()
