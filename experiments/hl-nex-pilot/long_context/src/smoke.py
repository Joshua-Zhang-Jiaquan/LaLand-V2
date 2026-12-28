"""Full-length plumbing check on an untrained tiny model. Never a quality measurement."""

from pathlib import Path
import torch, numpy as np
from laland.hl_model import Pair
from laland.hl_config import recipe
from laland.hl_checkpoint import publish
from distance import CAP, HALF, run

torch.manual_seed(42)
docs = np.random.default_rng(42).integers(0, 101, size=(32, 16896), dtype=np.uint32)
pair = Pair(recipe("tiny"), "slow", True).eval()
output = {}
for capacity in (1024, 4096):
    r = run(pair, torch.device("cpu"), docs, CAP, True, capacity)
    far = [x for x in r["answers"]["normal"] if x["gap"] > HALF]
    assert len(far) == 5 and all(x["eligible"] == int(capacity == 4096) for x in far)
    assert r["cache_pages"] == capacity
    output[str(capacity)] = dict(
        length=r["length"],
        cache_pages=r["cache_pages"],
        far=len(far),
        eligible_far=sum(x["eligible"] for x in far),
    )
    print(output, flush=True)
publish(Path("smoke.json"), dict(architecture="tiny untrained", device="cpu", checks=output))
