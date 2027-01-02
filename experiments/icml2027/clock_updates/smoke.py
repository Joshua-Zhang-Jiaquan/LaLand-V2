"""Check the six-update Gloo fingerprint and optional independent timing prefix."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from types import CodeType, FunctionType, SimpleNamespace

from generated_step import local
from reuse_updates import smoke
from stable_device.entry import WORKSPACE, base, bind, require
from . import _run, witnessed


def _worker(fn):
    # The two lookups live in pair(), which inherits this private dictionary.
    pairs = [c for c in fn.__code__.co_consts if type(c) is CodeType and c.co_name == "pair"]
    require(not fn.__closure__ and len(pairs) == 1
            and {"witnessed", "_run"} <= set(pairs[0].co_names), "changed CPU smoke helper")
    return FunctionType(fn.__code__, dict(fn.__globals__, witnessed=witnessed, _run=_run),
                        fn.__name__, fn.__defaults__)


_rank = _worker(smoke._rank)
_timed = bind(smoke._timed, _rank=_rank)


def _start(timing):
    text = smoke._start(timing)
    line = "from reuse_updates.smoke import "
    require(text.count(line) == 1, "changed CPU entry")
    return text.replace(line, "from clock_updates.smoke import ")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--timing", action="store_true", help="also check two fresh updates")
    args = parser.parse_args()
    env = SimpleNamespace(environ=dict(os.environ, CUBLAS_WORKSPACE_CONFIG=WORKSPACE))
    raw = bind(local.launch, START=_start(args.timing), os=env)("witness")
    digest = sha256(raw).hexdigest()
    require(digest == base.DRIVERS[1], f"different tiny D2 fingerprint {digest}")
    print(json.dumps(dict(version="clock-updates-cpu-v1", synthetic=True, approved=False,
                          credit_hours=0, world=2, exact=True, comparisons=5, witness_sha256=digest,
                          timed_prefix_updates=2 if args.timing else 0), sort_keys=True))
