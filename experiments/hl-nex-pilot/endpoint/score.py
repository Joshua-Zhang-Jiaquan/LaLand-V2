"""Per-document paired losses, using exactly the pilot trainer's development batches."""

import argparse
import os
from pathlib import Path

import torch
from laland.hl_checkpoint import model_at, publish
from laland.hl_config import digest
from laland.hl_data import Corpus, domain, validation_windows
from laland.hl_objective import chunk_ce, group_batch
from laland.hl_train import batch_args


@torch.no_grad()
def score(pair, run, group, device, modes):
    ids, valid, docs, offsets, seed, draw = batch_args(group, device, run, 0)
    losses = {}
    for mode in modes:
        state = pair.initial(len(ids), docs, offsets, seed, draw)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            h, *_ = pair.hidden(
                ids, state, False, control="zero_gate" if mode == "zero_gate" else None
            )
            ce = chunk_ce(
                h,
                pair.low.text_weight,
                ids,
                valid,
                chunk=run["config"].get("ce_chunk", 64),
            )
        if not torch.isfinite(ce).all():
            raise ValueError("Nonfinite loss")
        losses[mode] = ce.tolist()
    return losses


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("store", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    world = int(os.environ["WORLD_SIZE"])
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    corpus = Corpus(args.store)
    pair, m = model_at(args.checkpoint, device)
    run = m["run"]
    if (
        run["phase"] != "train"
        or run["data"] != corpus.digest
        or run["seed"] != 42
        or run["branch"] != 954
        or run["config"]["context"] != 4096
        or run["variant"] not in ("low", "iterative")
        or m["gate_scale"] != 1
    ):
        raise ValueError("Unexpected checkpoint")
    modes = ["full", "zero_gate"] if run["variant"] == "iterative" else ["low"]
    windows = validation_windows(corpus, "dev", 32)
    if len(windows) != 32:
        raise ValueError("Incomplete validation panel")
    rows = []
    for idx in windows[rank::world]:
        for group in group_batch(corpus.window(idx, "dev"), bounded=True).values():
            values = score(pair, run, group, device, modes)
            for j, piece in enumerate(group):
                count = int(sum(piece["active"][1:]))
                if not count:
                    continue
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
        args.out / f"part-{rank}.json",
        dict(
            step=m["step"],
            model=digest(m),
            data=run["data"],
            foundation=run["foundation"],
            windows=windows[rank::world],
            reference=m["validation"],
            rows=rows,
        ),
    )
    print(rank, len(rows), m["step"], flush=True)


if __name__ == "__main__":
    main()
