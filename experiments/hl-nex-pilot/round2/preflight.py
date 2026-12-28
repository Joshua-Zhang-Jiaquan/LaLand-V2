import numpy as np
from pathlib import Path
import torch
from evaluate import select_trials, evidence, score, retrieve, check, read, sha
from laland.hl_model import Pair
from laland.hl_config import recipe
from laland.hl_evaluate import incremental


def main():
    manifest = read(Path("panel/private.json"))
    meta = read(Path("panel/release.json"))
    check(
        sha(Path("panel/private.json")) == meta["private"]
        and sha(Path("panel/panel.u32")) == meta["sha256"]
    )
    check(len({d["content"] for d in manifest}) == len({d["path"] for d in manifest}) == 256)
    check(
        [d["domain"] for d in manifest]
        == [s for s in ("english", "chinese", "math", "qa") for _ in range(64)]
    )
    data = np.fromfile("panel/panel.u32", dtype="<u4").reshape(4, 64, 16896)
    for d in range(2):
        chosen = select_trials(data[d])
        print(d, chosen)
        for cap in [4096, 16384]:
            for j in range(20):
                x, y, page = evidence(data[d, chosen[j]], cap, j)
                check(
                    np.all(x[0, page * 128 + 8 : page * 128 + 12] == y[0])
                    and x.shape == (6, cap - 7)
                )
    print("256 documents and 80 retrieval trials verified")
    torch.manual_seed(42)
    doc = np.random.default_rng(42).integers(0, 101, 16896, dtype=np.uint32)
    with torch.inference_mode():
        for arm in ("low", "iterative"):
            pair = Pair(recipe("tiny"), arm).eval()
            r = retrieve(pair, doc, 4096, 9, "cpu")
            x, y, page = evidence(doc, 4096, 9)
            pred, ids, s = incremental(pair, x[0].tolist(), 1, 4, chunk=1024)
            check(r["exact"] == int(pred == y[0].tolist()))
            if ids is not None:
                check(r["hits"] == int(page in ids[0, -1].tolist()))
            t = torch.tensor(np.stack([doc[:2048]] * 2).astype("int64"))
            vals = score(pair, t)
            check(len(vals) == 2 and abs(vals[0] - vals[1]) < 1e-5)
    print("passed both models")


if __name__ == "__main__":
    main()
