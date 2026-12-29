"""Isolated approved-source bootstrap and offline result verification."""

import argparse
import hashlib
import importlib.abc
import importlib.util
import json
import os
from pathlib import Path
import sys

# Only the arithmetic observer and SDPA cost formulas come from the trainer.
# No worker, model loader, recipe, optimizer, scheduler or tokenizer is needed.
MODULES = {
    "long_probe": "__init__ qualify schema runner checks kv",
    "long_audit": "__init__ dense_bias sparse_trial",
    "numerics": "__init__ exclusion",
    "architecture": "__init__ archive config copy_read decoder lexical mass_audit memory network refinement routing vocabulary",
    "controls": "__init__ attention config network sparse",
    "training": "__init__ attention execution",
}
FILES = tuple(
    sorted(
        [
            f"experiments/icml2027/{package}/{name}.py"
            for package, modules in MODULES.items()
            for name in modules.split()
        ]
        + ["experiments/hl-block200/model.py", "experiments/hl-block200/data.py"]
    )
)


def require(condition):
    if not condition:
        raise ValueError("invalid admission")


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def source(root):
    require(root.resolve() == root and root.is_dir())
    records = []
    modules = {}
    for name in FILES:
        path = root / name
        require(path.resolve() == path and path.is_file())
        raw = path.read_bytes()
        records.append((name, digest(raw)))
        parts = path.relative_to(root).with_suffix("").parts[2:]
        package = parts[-1] == "__init__"
        key = ".".join(parts[:-1] if package else parts)
        require(key not in modules)
        modules[key] = path, package, raw
    identity = digest(json.dumps(records, separators=(",", ":")).encode())
    return identity, modules


class Pinned(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Execute verified bytes only. Ignore PYTHONPATH, pyc and unknown local siblings."""

    def __init__(self, modules):
        self.modules = modules
        self.packages = {k.split(".")[0] for k in modules}
        require(not any(k.split(".")[0] in self.packages for k in sys.modules))

    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] not in self.packages:
            return None
        if fullname not in self.modules:
            raise ModuleNotFoundError("module outside probe source list")
        file, package, _ = self.modules[fullname]
        return importlib.util.spec_from_loader(
            fullname, self, origin=str(file), is_package=package
        )

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        path, package, raw = self.modules[module.__name__]
        module.__file__ = str(path)
        if package:
            module.__path__ = []
        exec(compile(raw, str(path), "exec", dont_inherit=True), module.__dict__)


def check_file(path, expected):
    raw = path.read_bytes()
    require(expected == digest(raw))
    return raw


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--print-source-sha256", action="store_true")
    mode.add_argument("--verify-summary", type=Path)
    mode.add_argument("--out", type=Path)
    p.add_argument("--source-sha256")
    p.add_argument("--summary-sha256")
    args = p.parse_args()
    require(sys.flags.isolated and sys.dont_write_bytecode and Path(sys.argv[0]).is_absolute())
    entry = Path(__file__).absolute()
    root = entry.parents[3]
    require(entry == root / "experiments/icml2027/long_probe/qualify.py")
    pin, modules = source(root)
    if args.print_source_sha256:
        require(not args.source_sha256 and not args.summary_sha256)
        print(pin)
        return
    require(pin == args.source_sha256)
    sys.meta_path.insert(0, Pinned(modules))
    if args.verify_summary:
        from long_probe.schema import verify

        path = args.verify_summary
        require(path.is_absolute() and path == path.resolve() and path.name == "summary.json")
        require(path.is_file() and 0 < path.stat().st_size <= (1 << 20) and args.summary_sha256)
        raw = check_file(path, args.summary_sha256)
        report = json.loads(raw)
        verify(report, pin)
        require(
            raw
            == (
                json.dumps(report, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
            ).encode()
        )
        print(
            json.dumps(
                {"verified": True, "summary_sha256": digest(raw), "status": report["status"]},
                sort_keys=True,
            )
        )
        return
    require(not args.summary_sha256)
    target = args.out
    require(
        target.is_absolute() and target == target.resolve() and not target.is_relative_to(root)
    )
    require(target.parent.is_dir())
    world = int(os.environ.get("WORLD_SIZE", "0"))
    local = int(os.environ.get("LOCAL_WORLD_SIZE", "0"))
    rank = int(os.environ.get("RANK", "-1"))
    require(
        world == local == 8 and rank == int(os.environ.get("LOCAL_RANK", "-1")) and 0 <= rank < 8
    )
    require(os.environ.get("GROUP_RANK", "0") == "0")
    os.umask(0o077)
    from long_probe.runner import run

    run(target, pin, rank)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        # Keep private paths, node names, environment and tensor values out of public logs.
        print("long_probe failed", type(exc).__name__, file=sys.stderr, flush=True)
        sys.exit(1)
