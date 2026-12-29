"""Generated controls for the raw two-page branch, with labels confined to scoring."""

import json
import torch
from chain_pointer.receipts import synthetic_reader
from evidence_guard.fixtures import samples
from evidence_guard.gate import require
from .gate import Gates

SEED = 49472863
ROWS = 128


@torch.inference_mode()
def diagnostics():
    net, gates = synthetic_reader(), Gates()
    result = {}
    for name, cases in samples(SEED, ROWS).items():
        pair = cases.pair
        top = net(pair).top(pair)[:, :4]
        outcome = gates.decisions(net, pair, pair, top)
        correct = (top == cases.gold).all(-1) & (cases.gold >= 0).all(-1)
        stale = (top == cases.stale).all(-1) & (cases.stale >= 0).all(-1)
        result[name] = {
            key: dict(
                accepted=int(keep.sum()),
                correct=int((correct & keep).sum()),
                stale=int((stale & keep).sum()),
            )
            for key, keep in outcome.keep.items()
            if key not in ("native", "mixed")
        }
        if name.startswith("missing_shared_"):
            other = result[name.replace("missing_", "valid_")]
            require(
                all(
                    v["accepted"] == other[k]["accepted"] and v["correct"] == 0
                    for k, v in result[name].items()
                ),
                "distinguished identical pairs",
            )
    return dict(seed=SEED, rows_per_family=ROWS, fitted=False, selector=False, results=result)


if __name__ == "__main__":
    print(json.dumps(diagnostics(), sort_keys=True, allow_nan=False, indent=2))
