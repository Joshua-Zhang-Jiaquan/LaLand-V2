"""Use the same two D2 rank functions without importing torch in the launcher."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory, TemporaryFile
import time

START = """
import os,sys,types
fd=os.dup(1)
os.dup2(2,1)
from generated_step.driver import _rank
result=types.SimpleNamespace(value=b'')
_rank(int(sys.argv[1]),sys.argv[2],result)
with os.fdopen(fd,'wb') as out:
    if int(sys.argv[1]) == 0:
        if not result.value or len(result.value)>=1<<18:
            raise ValueError("bad paired report")
        out.write(result.value + b'\\n')
    elif result.value:
        raise ValueError("report on wrong rank")
"""


def launch(kind="baseline"):
    imports = {
        "baseline": "from generated_step.driver import _rank",
        "joint": "from generated_step.joint import _rank",
        "witness": "from generated_device.rehearse import _rank",
    }
    start = START.replace(imports["baseline"], imports[kind])
    # The only group is the loopback Gloo group of the fixed generated driver.
    env = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        GLOO_SOCKET_IFNAME="lo",
        CUDA_VISIBLE_DEVICES="",
    )
    with TemporaryDirectory() as directory, TemporaryFile() as report:
        store = (Path(directory).resolve() / "rendezvous").as_uri()
        children = []
        try:
            for rank in (0, 1):
                children.append(
                    subprocess.Popen(
                        [sys.executable, "-B", "-c", start, str(rank), store],
                        stdin=subprocess.DEVNULL,
                        stdout=report if rank == 0 else subprocess.DEVNULL,
                        env=env,
                    )
                )
            end = time.monotonic() + 360
            while True:
                rc = [p.poll() for p in children]
                if any(x not in (None, 0) for x in rc):
                    raise RuntimeError(f"generated Gloo rank failed {rc}")
                if rc == [0, 0]:
                    break
                if time.monotonic() >= end:
                    raise TimeoutError("generated Gloo comparison exceeded six minutes")
                time.sleep(0.1)
        finally:
            for child in children:
                if child.poll() is None:
                    child.terminate()
            for child in children:
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
        report.seek(0)
        raw = report.read(1 << 18)
        if not 0 < len(raw) < 1 << 18:
            raise ValueError("missing or oversize comparison")
        value = json.loads(raw)
        if not (
            value["synthetic"] is True
            and value["approved"] is False
            and value["world"] == 2
            and value["arm"] == "D2"
            and value["seed"] == 42
            and value["steps"]
            == ([10883, 10884, 10884] * 2 if kind == "witness" else [10883, 10884])
            and value["version"]
            == {
                "witness": "generated-device-v1",
                "joint": "generated-joint-v1",
                "baseline": "generated-step-v1",
            }[kind]
            and value["backend"] == "gloo"
            and raw
            == (
                json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
            ).encode()
        ):
            raise ValueError("wrong D2 comparison")
        return raw


if __name__ == "__main__":
    ArgumentParser(description=__doc__, allow_abbrev=False).parse_args()
    sys.stdout.buffer.write(launch())
