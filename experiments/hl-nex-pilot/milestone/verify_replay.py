"""Verify the actual 120 steps after restore, including rank 6's former OOM batch."""

import json
import math
import sys
from collections import Counter
from pathlib import Path

import import1250 as lineage
from laland.hl_checkpoint import publish, verify
from laland.hl_data import Corpus

require = lineage.require


def verify_replay(root, store):
    corpus = Corpus(store)
    folder = root / "iterative"
    end = verify(folder / "step-00002120", training=True)
    require(end["step"] == 2120 and end["run"]["data"] == corpus.digest, "endpoint")
    rows = [json.loads(line) for line in (folder / "train.jsonl").read_text().splitlines()]
    require(len(rows) == 120, "incomplete replay")
    for step, row in enumerate(rows, 2001):
        require(row["step"] == step and row["total"] == step * 524288, "wrong cursor")
        require(row["restored"] == (2000 if step == 2001 else None), "wrong restart")
        require(
            0 < row["peak_reserved"] <= row["peak_board_estimate"] <= 73 * 2**30, "memory limit"
        )
        require(
            0 < row["ce"] < math.inf and all(math.isfinite(v) for v in row["grad"].values()),
            "invalid update",
        )
        sources = Counter()
        active = 0
        for win in range((step - 1) * 128, step * 128):
            for p in corpus.window(win):
                sources[p["source"]] += len(p["ids"])
                active += int(p["active"][1:].sum())
        require(row["sources"] == sources and row["active_targets"] == active, "changed batch")
    require(math.isfinite(end["validation"]), "bad endpoint CE")
    return dict(
        start=2000,
        end=2120,
        updates=len(rows),
        macro_ce=end["validation"],
        peak_reserved_gib=max(r["peak_reserved"] for r in rows) / 2**30,
        peak_board_gib=max(r["peak_board_estimate"] for r in rows) / 2**30,
        step2032_board_gib=rows[31]["peak_board_estimate"] / 2**30,
        positions_per_second=100 * 524288 / sum(r["seconds"] for r in rows[20:]),
        gradient_check=lineage.read(root / "gradient.json"),
    )


if __name__ == "__main__":
    out = Path(sys.argv[1])
    publish(out / "replay.json", verify_replay(out, Path(sys.argv[2])))
