"""Run two disposable CPU ranks. All rendezvous and weight files are temporary."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory, TemporaryFile

RANK = """
import os, sys
from types import SimpleNamespace
out = os.dup(1)
os.dup2(2, 1)
from early_step.driver import _rank
result = SimpleNamespace(value=b'')
_rank(int(sys.argv[1]), sys.argv[2], result)
with os.fdopen(out, 'wb') as stream:
    if int(sys.argv[1]) == 0:
        stream.write(result.value + b'\\n')
    elif result.value:
        raise RuntimeError("extra summary")
"""


def launch():
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", GLOO_SOCKET_IFNAME="lo",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with TemporaryDirectory() as scratch, TemporaryFile() as output:
        store = (Path(scratch).resolve() / "group").as_uri()
        ranks = []
        try:
            for i in (0, 1):
                ranks.append(subprocess.Popen(
                    [sys.executable, "-B", "-c", RANK, str(i), store],
                    stdin=subprocess.DEVNULL,
                    stdout=output if i == 0 else subprocess.DEVNULL, env=env,
                ))
            for child in ranks:
                if child.wait(timeout=360) != 0:
                    raise RuntimeError("early CPU mirror failed")
        finally:
            for child in ranks:
                if child.poll() is None:
                    child.kill()
                child.wait()
        output.seek(0)
        raw = output.read()
        data = json.loads(raw)
        if (data["version"] != "early-d2-v2" or data["training_credit"] != 0
                or data["backend"] != "gloo" or data["world"] != 2
                or data["stream_candidate_exact"] is not True
                or not all(data[k]["restart_exact"] is True for k in ("packed", "stream", "stream_linked_second"))
                or raw != (json.dumps(data, sort_keys=True, allow_nan=False, indent=2) + "\n").encode()):
            raise ValueError("incomplete early check")
        return raw


if __name__ == "__main__":
    ArgumentParser(description=__doc__, allow_abbrev=False).parse_args()
    sys.stdout.buffer.write(launch())
