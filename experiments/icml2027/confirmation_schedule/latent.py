"""Training-only Philox4x32-10 random access for the latent denoiser.

The scalar word sequence is tested against PyTorch's ATen Philox4_32.
Absolute offsets count 32-token blocks, matching the recurrent state.
"""

import math

import torch

from data import check
from .plan import Schedule, STEPS, STRIDE, PHASES

TRAINING_KEY = 0x4C614C616E445632
MASK = (1 << 32) - 1
_LATENT_ROOTS = frozenset(
    Schedule(phase, label).root("latent") for phase, labels in PHASES.items() for label in labels
)


def _product(x, multiplier):
    # Use 16-bit halves so no signed int64 operation overflows on either device.
    bottom = (x & 65535) * multiplier
    top = (x >> 16) * multiplier + (bottom >> 16)
    return top >> 16, ((top & 65535) << 16) | (bottom & 65535)


def words(keys, offset, groups, device, *, key=TRAINING_KEY):
    """Return four exact unsigned 32-bit lanes per counter in signed int64 tensors."""
    check(
        type(key) is int
        and 0 <= key < 2**64
        and type(offset) is int
        and offset >= 0
        and type(groups) is int
        and groups > 0
        and offset + groups <= 2**32
        and len(keys) > 0
        and all(type(k) is int and 0 <= k <= MASK for k in keys),
        "invalid Philox coordinates",
    )
    x = torch.arange(offset, offset + groups, device=device, dtype=torch.long)[None, :]
    z = torch.tensor(keys, device=device, dtype=torch.long)[:, None]
    y = torch.zeros_like(x)
    w = torch.zeros_like(z)
    a, b = key & MASK, key >> 32
    for _ in range(10):
        u, v = _product(x, 0xD2511F53)
        r, s = _product(z, 0xCD9E8D57)
        x, y, z, w = (r ^ y ^ a), s, (u ^ w ^ b), v
        a = (a + 0x9E3779B9) & MASK
        b = (b + 0xBB67AE85) & MASK
    return torch.stack((x, y, z, w), dim=-1).reshape(len(keys), groups * 4)


def checked_keys(keys, first_block, blocks):
    check(
        isinstance(keys, (tuple, list))
        and all(type(k) is int for k in keys)
        and len(set(keys)) == len(keys) > 0
        and type(first_block) is int
        and first_block >= 0
        and blocks > 0,
        "explicit unique training subsequences required",
    )
    origin = (keys[0] // STRIDE) * STRIDE
    check(origin in _LATENT_ROOTS, "outside registered latent families")
    step = (keys[0] - origin) // 64
    check(
        1 <= step <= len(STEPS)
        and (first_block + blocks) * 32 <= STEPS[step - 1][1]
        and all(
            type(k) is int and 0 <= k - origin - step * 64 < STEPS[step - 1][2] for k in keys
        ),
        "mixed update or invalid latent span",
    )


@torch.no_grad()
def gaussian(x, seeds, block_offset):
    """Use only with explicitly attributed training calls. The serving RNG is separate."""
    batch, blocks, t, d = x.shape
    check(
        batch > 0
        and t == 32
        and 0 < d <= 256
        and isinstance(seeds, (list, tuple))
        and len(seeds) == batch,
        "latent shape or seed rows",
    )
    checked_keys(seeds, block_offset, blocks)
    values = words(seeds, block_offset * t * d // 4, blocks * t * d // 4, x.device)
    # Retain the old conversion and clipping law while changing the address generator.
    u = ((values & 0xFFFFFF).float() + 0.5) * (2.0 / 2**24) - 1.0
    return (math.sqrt(2.0) * torch.erfinv(u.clamp(-0.99999988, 0.99999988))).view_as(x)
