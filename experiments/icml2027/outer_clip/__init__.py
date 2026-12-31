"""Optional active-clipping extension for the two-rank synthetic CPU rehearsal."""

from hashlib import sha256
import math
from pathlib import Path

import outer_ddp

WIDTHS = (256, 288, 256)
PATHS = (("cast", "original"), ("cast", "bypass"), ("both", "original"), ("both", "bypass"))
require = outer_ddp.require


def source_digest():
    here = Path(__file__).resolve().parent
    hasher = sha256(bytes.fromhex(outer_ddp.source_digest()))
    for name in ("__init__.py", "__main__.py", "worker.py"):
        hasher.update(sha256((here / name).read_bytes()).digest())
    return hasher.hexdigest()


def verify(updates):
    require(len(updates) == len(WIDTHS), "missing reference steps")
    for step, row in enumerate(updates, 1):
        require(row["step"] == row["post"]["step"] == step, "optimizer clock")
        require(math.isfinite(row["norm"]) and row["norm"] > 1.0
                and 0 < row["coefficient"] < 1
                and math.isclose(row["coefficient"], 1 / (row["norm"] + 1e-6), rel_tol=2e-7)
                and math.isclose(row["clipped_norm"], 1.0, rel_tol=2e-6),
                "inactive or inconsistent clipping")
        require(row["pre_clip"] != row["post"]["gradients"]
                and len(set(row["first_local"])) == 2, "missing gradient evidence")
    for name in ("pre_clip", "sum"):
        require(len({row[name] for row in updates}) == len(updates), "repeated gradient")
    for name in ("model", "moments", "gradients"):
        require(len({row["post"][name] for row in updates}) == len(updates),
                "repeated optimizer or gradient state")
