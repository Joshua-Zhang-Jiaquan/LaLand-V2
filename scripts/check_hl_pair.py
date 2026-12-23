"""Inference-only paired serialization check with real 32-bit token IDs. No updates."""

import argparse
import gc
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from laland.hl_checkpoint import model_at, publish_pair
from laland.hl_config import digest, ownership, recipe
from laland.hl_data import Corpus, fixture, pack
from laland.hl_model import Pair
from laland.hl_objective import Objective


@torch.inference_mode()
def check(size):
    torch.manual_seed(42)
    torch.set_num_threads(4)
    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        config = recipe(size)
        raw = fixture(path / "raw", wide=True)
        pack(raw, path / "packed", 32)
        data = Corpus(path / "packed")
        ids = data.window(0)[0]["ids"]
        assert list(ids[:2]) == [65536, 248319]
        x = torch.tensor(ids[:10])[None]
        model = Pair(config, "iterative").eval()
        counts = ownership(model)
        run = dict(
            config=config,
            variant=model.variant,
            history=True,
            data=data.digest,
            tokenizer=digest(None),
            world=1,
            seed=42,
            phase="inference-fixture",
        )
        before = model(x)[0, -1].clone()
        assert torch.isfinite(before).all()
        ck = publish_pair(
            path,
            run,
            0,
            Objective(model).state_dict(),
            dict(cursor=0, rng=torch.get_rng_state()),
            counts,
            1.0,
        )
        del model
        gc.collect()
        restored, _ = model_at(ck)
        after = restored(x)[0, -1]
        assert torch.equal(before, after)
        print(
            json.dumps(
                dict(
                    size=size,
                    owners=counts,
                    fixture=True,
                    input_ids=ids[:2].tolist(),
                    finite=True,
                    identical=True,
                    vocabulary=len(after),
                    updates=0,
                )
            )
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--size", choices=["pilot", "full"], default="pilot")
    check(p.parse_args().size)
