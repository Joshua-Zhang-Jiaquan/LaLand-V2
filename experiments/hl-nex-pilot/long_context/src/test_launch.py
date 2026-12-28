"""Exercise launcher command lines against the real option parser with no GPUs."""

import argparse, os, shutil, subprocess
from pathlib import Path
import pytest
from laland.hl_train import configuration, options
from distance import SPECS


@pytest.mark.parametrize("arm", list(SPECS))
def test_launcher(arm, tmp_path):
    z = tmp_path / "hl-next16"
    (z / "src").mkdir(parents=True)
    shutil.copy(Path(__file__).with_name("train16.sh"), z / "src")
    (z / "training.sha256").write_text(
        subprocess.check_output(["sha256sum", "src/train16.sh"], cwd=z, text=True)
    )
    source = tmp_path / "hl-cache-fe920d6/source/scripts"
    source.mkdir(parents=True)
    (source / "hl.sh").write_text('printf "%s " "$@" >>"$TRACE"\necho >>"$TRACE"\n')
    binary = tmp_path / "python"
    binary.write_text("#!/bin/bash\nexit 0\n")
    binary.chmod(0o700)
    trace = tmp_path / "trace"
    env = dict(os.environ, PATH=str(tmp_path) + ":" + os.environ["PATH"], TRACE=str(trace))
    subprocess.run(["bash", "src/train16.sh", arm, "test"], env=env, cwd=z, check=True)
    entries = [line.split() for line in trace.read_text().splitlines()]
    assert [x[0] for x in entries] == ["hardware", "probe", "profile"] + ["check", "train"] * 4
    for e, step in zip(
        entries[1:], [1252, 1370, 1282, 1282, 1314, 1314, 1346, 1346, 1378, 1378], strict=True
    ):
        a = options(argparse.ArgumentParser()).parse_args(e[1:])
        cfg = configuration(a)
        assert a.steps == step and a.micro == 1 and cfg["context"] == 16384 and cfg["windows"] == 32
        assert (a.variant, a.history) == SPECS[arm]
        assert a.parent.name == "step-00001250" and a.foundation.name == "step-00000954"
        if e[0] in ("check", "train") and step != 1282:
            assert a.resume == a.out / f"step-{step-32:08d}"
        else:
            assert a.resume is None
