"""Prepare an extension on matching hardware or verify a completed slice."""

import json, math
from pathlib import Path
import import1250 as lineage
from laland.hl_checkpoint import verify
from laland.hl_config import digest
from laland.data import checksum
from sample import read, require
from distance import SPECS


def setup(root, out, arm, hardware):
    proof = read(root / "audit-ACBD.json")
    require(
        set(proof["parents"]) == set(SPECS)
        and proof["train_store_digest"] == checksum(root / "store/manifest.json"),
        "missing release",
    )
    require(
        (root / "eval01/status").read_text().strip() == "complete"
        and (root / "eval01/exit").read_text().split()[0] == "0",
        "development evaluation incomplete",
    )
    require(set(read(root / "eval01/distance-summary.json")) == set(SPECS), "missing results")
    target = lineage.hardware(hardware)
    current = root.parent / "hl-round2/a01"
    for src, name, variant in [
        (current / "foundation/step-00000954", "foundation", "low"),
        (current / arm / "train/step-00001250", "parent", SPECS[arm][0]),
    ]:
        m = verify(src, training=True)
        run = m["run"]
        require(
            run["variant"] == variant and run["seed"] == 42 and run["horizon"] == 3815, "trajectory"
        )
        lineage.compatible(run["target"], target)
        if name == "foundation":
            base = m["files"]["L.pt"]
            require(m["step"] == 954, "foundation")
        else:
            require(
                m["step"] == 1250 and digest(m) == proof["parents"][arm]["checkpoint"],
                "wrong parent",
            )
            require(run["foundation"] == base and run["history"] == SPECS[arm][1], "wrong fork")
            require(
                read(root / f"eval01/{arm}-0-1024.json")["manifest"] == digest(m),
                "wrong evaluation",
            )
        lineage.imported(src, out / name, m, dict(run, target=target))


def validate(path, step):
    m = verify(path / f"step-{step:08d}", training=True)
    rows = [json.loads(x) for x in (path / "train.jsonl").read_text().splitlines()]
    require(
        m["step"] == step and m["run"]["origin"] == 1250 and m["run"]["extension"]["limit"] == 1378,
        "step",
    )
    require(len(rows) == step - 1250, "update count")
    for i, x in enumerate(rows, 1251):
        require(
            x["step"] == i and x["positions"] == 524288 and 0 < x["active_targets"] <= 524288,
            "exposure",
        )
        require(
            0 < x["ce"] < math.inf and all(math.isfinite(g) for g in x["grad"].values()),
            "nonfinite",
        )
        require(
            0 < x["peak_reserved"] <= 70 * 2**30
            and x["peak_reserved"] <= x["peak_board_estimate"] <= 73 * 2**30,
            "memory",
        )
    require(0 < m["validation"] < math.inf, "validation")
    print(
        path.name,
        step,
        digest(m),
        m["validation"],
        sum(r["wall_seconds"] for r in rows) * 8 / 3600,
        flush=True,
    )


if __name__ == "__main__":
    import sys

    if sys.argv[1] == "setup":
        setup(
            Path(__file__).resolve().parents[1], Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
        )
    elif sys.argv[1] == "validate":
        validate(Path(sys.argv[2]), int(sys.argv[3]))
    else:
        raise ValueError("invalid mode")
