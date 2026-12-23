"""Publish only the two serving owners and pair manifest. No optimizer or teacher."""

import argparse
import shutil
import tempfile
from pathlib import Path

from .hl_checkpoint import model_at, publish, verify
from .hl_config import digest, ownership


def export(source, out):
    source, out = Path(source), Path(out)
    meta = verify(source)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(exist_ok=True, parents=True)
    temp = Path(tempfile.mkdtemp(dir=out.parent, prefix=".export-"))
    meta["files"] = {k: meta["files"][k] for k in ("L.pt", "H.pt")}
    for name in meta["files"]:
        shutil.copyfile(source / name, temp / name)
    meta["export"] = True
    publish(temp / "complete.json", dict(meta, digest=digest(meta)))
    pair, _ = model_at(temp)
    if ownership(pair) != meta["owners"]:
        raise ValueError("Export owner mismatch")
    temp.rename(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    export(args.checkpoint, args.out)
