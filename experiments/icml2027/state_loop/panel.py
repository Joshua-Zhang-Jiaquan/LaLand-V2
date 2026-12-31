"""Only the next 256 tokens of the existing 256 development documents."""

import json
import os

import numpy as np

from cycle_four import supplement as prior
from data import check, PANEL

SUPPLEMENT = "f7dde0e655b64758d5392b4d223b5e5ff13f2aaf3ce152a1b7c028bb0c259e3d"
START = 17152
END = 17408


def derive(root):
    """Never read beyond the authenticated development document boundaries."""
    folder = root.parent / "hl-round2" / "panel"
    release = json.loads(
        prior._verified((folder / "release.json").read_bytes(), prior.RELEASE)
    )
    check(
        release["split"] == "dev"
        and release["documents"] == 256
        and release["sha256"] == PANEL,
        "development only",
    )
    table = json.loads(
        prior._verified((folder / "private.json").read_bytes(), release["private"])
    )
    panel = prior._verified((folder / "panel.u32").read_bytes(), PANEL)
    last = prior.load(root).reshape(256, 256)
    check(len(table) == 256 and len(panel) == 256 * 16896 * 4, "development inventory")
    result = np.full((256, 256), prior.SHORT, dtype="<u4")
    for i, item in enumerate(table):
        offset, length = item["offset"], item["length"]
        check(
            item["domain"] == prior.DOMAINS[i // 64]
            and type(offset) is type(length) is int
            and offset >= 0
            and 16896 <= length <= 131072,
            "unverified development bounds",
        )
        if length < END:
            continue
        with open(item["path"], "rb", buffering=0) as f:
            f.seek(4 * offset)
            raw = prior._verified(f.read(4 * length), item["content"])
        check(
            len(raw) == 4 * length
            and raw[: 4 * START]
            == panel[i * 4 * 16896 : (i + 1) * 4 * 16896] + last[i].tobytes(),
            "different development prefix",
        )
        result[i] = np.frombuffer(raw, dtype="<u4", offset=4 * START, count=256)
    return prior._verified(result.tobytes(), SUPPLEMENT)


def path(root):
    folder = root.parent / "hl-state-loop"
    check(
        not folder.is_symlink() and not (folder / prior.NAME).is_symlink(),
        "redirected panel",
    )
    return folder / prior.NAME


def load(root):
    raw = prior._verified(path(root).read_bytes(), SUPPLEMENT)
    return np.frombuffer(raw, dtype="<u4").reshape(4, 64, 256)


def stage(root):
    target = path(root)
    if not target.parent.exists():
        raw = derive(root)
        target.parent.mkdir(mode=0o700)
        with os.fdopen(
            os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb"
        ) as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
    load(root)


if __name__ == "__main__":
    from pathlib import Path
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot", type=Path, required=True)
    args = p.parse_args()
    stage(args.pilot.resolve(strict=True))
    print(SUPPLEMENT)
