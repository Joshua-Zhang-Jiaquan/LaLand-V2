"""Run approved jobs under the original shared lease and cumulative ledger.

Keep the scheduler ledger on the notebook's private store. The release and
worker outputs live on the private mount visible at both ends, so training and
checkpointing do not require an online file relay or a second scheduler.
"""

from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile

from confirmation_training.binding import bind
from data import read, sha
from iterative import operator as base
from ops import controller as ops
from .campaign import phase, validate, ROSTER, VERSION, Recipe, design, require
from .worker import module


def shared(pilot):
    return pilot.parent / "icml2027" / "round-four"


def spec_for(config, minutes):
    spec = dict(
        kind="train",
        phase=phase(config["steps"]),
        minutes=minutes,
        config=config,
        id=Recipe(**config).id,
    )
    validate(spec)
    return spec


def inventory(private, spec):
    valid = {design(arm)["id"] for arm in ROSTER}
    require(validate(spec) in valid, "outside reviewed roster")
    for path in (private / "ledger").glob("*/*/spec.json"):
        prior = read(path)
        if prior["id"].startswith(VERSION + "-"):
            require(
                prior["id"] in valid and path.parent.parent.name == prior["id"],
                "unexpected fourth round job",
            )
            validate(prior)


def checked_directory(path):
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    require(path.resolve() == path and not path.stat().st_mode & 0o077, "private root required")


def mirror(private, pilot, commit):
    root = shared(pilot)
    checked_directory(root)
    for sub in ("ledger", "release", "results", "locks"):
        checked_directory(root / sub)
    src = private / "release" / commit
    dest = root / "release" / commit
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            code = Path(tmp) / "code"
            shutil.copytree(src, code)
            code.rename(dest)
    require(
        dest.resolve() == dest and sha(src / "files.sha256") == sha(dest / "files.sha256"),
        "different worker release",
    )
    subprocess.run(["sha256sum", "--check", "--quiet", "files.sha256"], check=True, cwd=dest)
    return dest


def command(args):
    shell, script, folder, store, data, pin = args
    work, private, pilot = map(Path, (folder, store, data))
    rid = work.parent.name
    root = shared(pilot)
    require(
        shell == "bash"
        and script.endswith("/ops/worker.sh")
        and work.resolve() == work
        and work == private / "ledger" / rid / work.name
        and sha(work / "manifest.json") == pin,
        "unexpected training operation",
    )
    manifest = read(work / "manifest.json")
    code = mirror(private, pilot, manifest["commit"])
    require(
        not (root / "pause").exists() and sha(code / "files.sha256") == manifest["release"],
        "worker storage held or wrong release",
    )
    remote = root / "ledger" / rid / work.name
    remote.mkdir(parents=True, mode=0o700, exist_ok=False)
    require(remote.resolve() == remote, "redirected ledger")
    for name in ("manifest.json", "spec.json", "config.json"):
        shutil.copyfile(work / name, remote / name)
        require(sha(work / name) == sha(remote / name), "changed dispatch inputs")
    key = manifest["iterative_review"] + ".json"
    lock = root / "locks" / VERSION / key
    checked_directory(lock.parent)
    source = private / "locks" / VERSION / key
    if not lock.exists():
        ops.save(lock, read(source), True)
    require(lock.resolve() == lock and read(lock) == read(source), "ticket altered")
    out = root / "results" / rid
    alias = private / "results" / rid
    require(out.resolve() == out, "redirected result")
    if work.name == "001":
        require(not out.exists() and not alias.is_symlink(), "unexpected previous results")
        alias.symlink_to(out, target_is_directory=True)
    require(alias.is_symlink() and alias.resolve() == out, "wrong results volume")
    return shlex.join(
        [
            "bash",
            str(code / "experiments/icml2027/cycle_four/worker.sh"),
            str(remote),
            str(root),
            str(pilot),
            pin,
        ]
    )


def preflight(recipe, root, review):
    from .train import preflight as check

    check(recipe, root, review)


class Controller:
    """Retain live admission hooks even when the shared guard installs its query filter."""

    def __getattr__(self, key):
        if key == "submit":
            return bind(ops.submit, validate_spec=validate)
        return getattr(ops, key)


execute = bind(
    base.execute,
    ops=Controller(),
    VERSION=VERSION,
    spec_for=spec_for,
    Recipe=Recipe,
    inventory=inventory,
    preflight=preflight,
    module=module,
    command=command,
)
