"""Independent FP32 development check. Keep the training recipe and limit CE workspace."""

import argparse
import time
from pathlib import Path

import torch
from laland.hl_checkpoint import model_at, publish
from laland.hl_config import digest
from laland.hl_data import Corpus, domain, validation_windows
from laland.hl_objective import group_batch
from score import score


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "store", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    corpus = Corpus(args.store)
    pair, m = model_at(args.checkpoint)
    run = m["run"]
    if (
        run["data"] != corpus.digest
        or run["variant"] != "iterative"
        or run["branch"] != 954
        or run["seed"] != 42
        or m["gate_scale"] != 1
    ):
        raise ValueError("Unexpected checkpoint")
    limited = dict(run, config=dict(run["config"], ce_chunk=256))
    panel = validation_windows(corpus, "dev", 32)
    args.out.mkdir(exist_ok=True)
    t = time.monotonic()
    for idx in panel:
        path = args.out / f"part-{idx}.json"
        if path.is_file():
            continue
        rows = []
        for group in group_batch(corpus.window(idx, "dev"), bounded=True).values():
            values = score(pair, limited, group, torch.device("cpu"), ["full", "zero_gate"])
            for j, piece in enumerate(group):
                count = int(sum(piece["active"][1:]))
                if count:
                    rows.append(
                        dict(
                            window=idx,
                            doc=digest(piece["document"]),
                            offset=piece["offset"],
                            mask=digest(piece["active"].tolist()),
                            domain=domain(piece["source"]),
                            n=count,
                            **{key: v[j] for key, v in values.items()},
                        )
                    )
        publish(
            path,
            dict(
                step=m["step"],
                model=digest(m),
                data=run["data"],
                foundation=run["foundation"],
                windows=[idx],
                reference=m["validation"],
                rows=rows,
            ),
        )
        print("window", idx, "elapsed", round(time.monotonic() - t, 1), flush=True)


if __name__ == "__main__":
    main()
