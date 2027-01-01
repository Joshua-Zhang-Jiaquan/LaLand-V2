"""Two isolated loopback Gloo ranks. The parent process needs no Torch import."""

from argparse import ArgumentParser
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace


def _mirror(full, control):
    import torch
    from generated_device.rehearse import pair
    from generated_step.driver import CPU
    from vocab_qualify.protocol import check
    from . import run
    from .engine import execute

    # A separate trusted trajectory, completed before the fresh candidate clock.
    reference = pair()
    events = []
    rng = torch.get_rng_state()
    if control:
        from confirmation_training.binding import bind
        from .engine import _update

        check(full and CPU.type == "cpu", "control requires a complete CPU mirror")
        untimed = bind(_update, Sections=lambda device: None)
        report = bind(execute, _update=untimed)(CPU, events.append)
    else:
        report = (run(CPU, events.append) if full
                  else execute(CPU, events.append, _limit=2))
    updates = report["updates"]
    check(
        report["initial"] == reference["initial"] and report["settings"] == reference["settings"]
        and torch.equal(rng, torch.get_rng_state()) and len(updates) == (120 if full else 2),
        "different initialization, recipe, RNG or update count",
    )
    for index, item in enumerate(updates[:2], 1):
        ref = reference["updates"][f"c{index}"]
        check(
            item["metrics"] == ref["metrics"] and item["data"] == ref["identity"]["data"]
            and item["state"] == {k: v for k, v in ref["state"].items() if k != "preclip"},
            "generated teacher trajectory or post-clip update changed",
        )
    expected = [] if torch.distributed.get_rank() else [dict(event="update", **u) for u in updates]
    check(events == expected, "rank-zero progress channel")
    return report


def _rank(rank, directory, full, control):
    from confirmation_training.binding import bind
    from generated_step import driver

    result = SimpleNamespace(value=b"")
    store = (Path(directory) / "rendezvous").as_uri()
    bind(driver._rank, run=lambda: _mirror(full, control))(rank, store, result)
    if rank == 0:
        (Path(directory) / "result").write_bytes(result.value)


def launch(*, full=False, control=False):
    """Run in new single-thread CPU interpreters. Keep scratch outside the checkout."""
    if control and not full:
        raise ValueError("control requires --full")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", GLOO_SOCKET_IFNAME="lo",
               MKL_NUM_THREADS="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    start = ("from sustained_step.rehearse import _rank; import sys; "
             "_rank(int(sys.argv[1]), sys.argv[2], sys.argv[3] == '1', sys.argv[4] == '1')")
    with TemporaryDirectory() as scratch:
        root = Path(scratch).resolve()
        children = []
        try:
            for rank in (0, 1):
                children.append(subprocess.Popen(
                    [sys.executable, "-B", "-c", start, str(rank), str(root), str(int(full)), str(int(control))],
                    env=env, stdin=subprocess.DEVNULL,
                ))
            for child in children:
                if child.wait(timeout=1200 if full else 360):
                    raise RuntimeError("failed CPU rehearsal")
            return (root / "result").read_bytes() + b"\n"
        finally:
            for child in children:
                if child.poll() is None:
                    child.kill()
                child.wait()


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--full", action="store_true", help="all 120 tiny CPU updates")
    parser.add_argument("--control", action="store_true", help="omit section clocks on CPU")
    sys.stdout.buffer.write(launch(**vars(parser.parse_args())))
