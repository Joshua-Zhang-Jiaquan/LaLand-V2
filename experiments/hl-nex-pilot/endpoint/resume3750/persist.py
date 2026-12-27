"""Reserve space in advance. Copy to the existing extents and verify before rename."""
import json
import os
import shutil
import sys
from pathlib import Path

from laland.hl_checkpoint import verify

PARENT = "8f6e097621d3ff769fd2110d1c660a091cc3bb8a2d1ad462cbe3533ab18e80d2"


def reserve(base, folder):
    folder.mkdir(mode=0o700)
    manifest = json.loads((base / "complete.json").read_text())
    if manifest["digest"] != PARENT or manifest["step"] != 3750:
        raise ValueError("wrong parent")
    for name in manifest["files"]:
        if Path(name).name != name:
            raise ValueError("invalid name")
        with (base / name).open("rb") as src, (folder / name).open("xb") as dest:
            shutil.copyfileobj(src, dest, 8 << 20)
            dest.write(bytes(1 << 20))
            dest.flush()
            os.fsync(dest.fileno())
    (folder / "reserved").write_text(PARENT)


def persist(work, folder, output):
    source = work / "step-00003815"
    target = output / source.name
    if target.exists() or (folder / "reserved").read_text() != PARENT:
        raise ValueError("unavailable reservation")
    manifest = verify(source, training=True)
    if manifest["step"] != 3815 or manifest["run"]["variant"] != "low":
        raise ValueError("wrong endpoint")
    output.mkdir(exist_ok=True)
    for path in work.glob("*.json*"):
        shutil.copyfile(path, output / path.name)
    for name in manifest["files"]:
        with (source / name).open("rb") as src, (folder / name).open("r+b") as dest:
            shutil.copyfileobj(src, dest, 8 << 20)
            dest.truncate()
            dest.flush()
            os.fsync(dest.fileno())
    shutil.copyfile(source / "complete.json", folder / "complete.json")
    verify(folder, training=True)
    (folder / "reserved").unlink()
    folder.rename(target)


if __name__ == "__main__":
    command = {"reserve": reserve, "persist": persist}[sys.argv[1]]
    command(*map(Path, sys.argv[2:]))
