import json
from concurrent.futures import ThreadPoolExecutor
import shutil
import shlex
import subprocess
import pytest

from cycle_three import transfer as t


def test_corruption(tmp_path):
    pipe = tmp_path / "data"
    t.allocate(tmp_path / "slot")
    t.frame(pipe, b"Swrong")
    with pytest.raises(ValueError, match="stream checksum"):
        t.receive(pipe, tmp_path / "target")
    assert pipe.exists()


def test_frames(tmp_path, monkeypatch):
    monkeypatch.setattr(t, "BLOCK", 29)
    src = tmp_path / "source"
    dst = tmp_path / "dest"
    pipe = tmp_path / "data"
    t.allocate(tmp_path / "slot")
    inode = (tmp_path / "slot").stat().st_ino
    src.write_bytes(bytes(range(212)))
    with ThreadPoolExecutor(1) as ex:
        future = ex.submit(t.receive, pipe, dst)
        assert t.send(pipe, src) == future.result() == t.sha(src)
    assert dst.read_bytes() == src.read_bytes() and not pipe.exists()
    assert (tmp_path / "slot").stat().st_ino == inode and (
        tmp_path / "slot"
    ).stat().st_size == t.SLOT


def test_roundtrip(tmp_path):
    pilot = tmp_path / "input" / "pilot"
    pilot.mkdir(parents=True)
    private = tmp_path / "store"
    rid = t.VERSION + "-c3-f2-s42"
    code = private / "release" / "commit" / "experiments/icml2027/cycle_three"
    code.mkdir(parents=True)
    shutil.copyfile(t.__file__, code / "transfer.py")
    locks = private / "locks" / t.VERSION
    locks.mkdir(parents=True)
    (locks / "review.json").write_text("{}")
    for num, steps in [(1, 120), (2, 512)]:
        work = private / "ledger" / rid / f"{num:03d}"
        work.mkdir(parents=True)
        (work / "manifest.json").write_text(
            json.dumps(dict(commit="commit", iterative_review="review"))
        )
        (work / "config.json").write_text(json.dumps(dict(steps=steps)))
        (work / "spec.json").write_text('{"minutes":1}')
        (code / "worker.sh").write_text(
            """set -eu
w=$1
f="$2/results/"""
            + rid
            + """"
mkdir -p "$f"
cd "$f"
"""
            + ("test -f step-000120.pt\n" if num == 2 else "")
            + f"""
printf 'new state' > step-{steps:06}.pt
s=$(sha256sum step-{steps:06}.pt|cut -d' ' -f1)
echo '{{"step":{steps},"file":"step-{steps:06}.pt","sha256":"'\"$s\"'"}}' >latest.json
cp latest.json step-{steps:06}.json
echo complete >status
echo 0 >"$w/exit"
"""
        )
        command = t.stage(work, private, pilot, t.sha(work / "manifest.json"))
        with ThreadPoolExecutor(1) as pool:
            peer = pool.submit(t.store, work, pilot)
            cmd = subprocess.Popen(shlex.split(command))
            try:
                peer.result(timeout=30)
                assert cmd.wait(timeout=10) == 0
            finally:
                if cmd.poll() is None:
                    cmd.terminate()
        assert t.read(private / "results" / rid / "latest.json")["step"] == steps
        assert (work / "transferred.json").exists()
