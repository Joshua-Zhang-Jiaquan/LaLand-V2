"""Run only the two explicit local CPU ranks. Print JSON on success."""

from contextlib import suppress
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

from . import check as require, ARMS

MEMORY = Path("/sys/fs/cgroup/memory.stat")


def anonymous():
    for line in MEMORY.read_text().splitlines():
        key, count = line.split()
        if key == "anon":
            return int(count)
    raise RuntimeError("no cgroup anon counter")


def run():
    interrupted = False

    def stop(signum, frame):
        nonlocal interrupted
        interrupted = True

    require(len(sys.argv) == 2 and sys.argv[1] in ARMS, "expected a single reader name")
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        GLOO_SOCKET_IFNAME="lo",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        TOKENIZERS_PARALLELISM="false",
    )
    require(anonymous() < 11_800_000_000, "insufficient starting headroom")
    workers = []
    signals = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
    with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
        previous = {sig: signal.signal(sig, stop) for sig in signals}
        try:
            end = time.monotonic() + 840
            for rank in range(2):
                require(not interrupted, "launcher interrupted")
                workers.append(
                    subprocess.Popen(
                        [
                            sys.executable,
                            "-B",
                            "-m",
                            "joint_ddp.worker",
                            tmp,
                            str(rank),
                            sys.argv[1],
                        ],
                        env=env,
                        start_new_session=True,
                        stdout=sys.stderr,
                    )
                )
            while True:
                require(not interrupted, "launcher interrupted")
                status = [p.poll() for p in workers]
                require(anonymous() < 14_200_000_000, "cgroup anon cap reached")
                require(time.monotonic() < end, "rehearsal timed out")
                require(all(code in (0, None) for code in status), "rank failed")
                if status == [0, 0]:
                    return (Path(tmp) / "result.json").read_text()
                time.sleep(0.2)
        finally:
            for p in workers:
                if p.poll() is None:
                    with suppress(ProcessLookupError):
                        os.killpg(p.pid, signal.SIGTERM)
            for p in workers:
                try:
                    p.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    with suppress(ProcessLookupError):
                        os.killpg(p.pid, signal.SIGKILL)
                    p.wait()
            for sig, handler in previous.items():
                signal.signal(sig, handler)


if __name__ == "__main__":
    sys.stdout.write(run())
