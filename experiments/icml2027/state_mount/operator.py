"""Stage a single already reviewed student attempt under the caller's exclusive lease."""

import os
import shlex
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from campaign import matrix
from confirmation_training.binding import bind
from ops import controller as ops
from state_loop import recipe, train, worker

from . import verify as v
from .verify import directory, regular, require, shared


def _mkdir(path):
    require(path.resolve() == path, "redirected parent")
    path.mkdir(mode=0o700, exist_ok=True)
    return directory(path, True)


def _copy(src, dest):
    with regular(src).open("rb") as source, dest.open("xb") as target:
        os.fchmod(target.fileno(), 0o600)
        shutil.copyfileobj(source, target, length=1 << 20)
        target.flush()
        os.fsync(target.fileno())


def _stage(dest, populate):
    """Publish an entire verified directory in one same-filesystem rename."""
    with TemporaryDirectory(dir=dest.parent) as tmp:
        folder = _mkdir(Path(tmp) / "stage")
        populate(folder)
        require(not os.path.lexists(dest), "already staged")
        folder.rename(dest)


def _release(source, code, release):
    v.inventory(source, release)
    for name in v.ENTRY:
        require(
            v.sha(source / v.ICML / name) == v.sha(Path(__file__).resolve().parents[1] / name),
            "different mount adapter",
        )
    if not os.path.lexists(code):

        def populate(folder):
            shutil.copytree(source, folder, dirs_exist_ok=True, symlinks=True)
            folder.chmod(0o700)
            v.inventory(folder, release)

        _stage(code, populate)
    else:
        v.inventory(directory(code, True), release)


def _teacher(paths, dest, expected):
    if not os.path.lexists(dest):

        def populate(folder):
            for path in paths:
                _copy(path, folder / path.name)
            v.teacher(folder, expected, mounted=True)

        _stage(dest, populate)
    else:
        v.teacher(dest, expected, mounted=True)


def _ticket(path, target):
    if not os.path.lexists(target):
        with TemporaryDirectory(dir=target.parent) as tmp:
            staged = Path(tmp) / target.name
            _copy(path, staged)
            require(v.sha(staged) == v.sha(path), "review changed")
            os.link(staged, target)
    require(v.sha(regular(target, True)) == v.sha(path), "different worker review")


def _attempt(work, remote, alias, out):
    previous = {f"{i:03d}" for i in range(1, int(work.name))}
    require({p.name for p in work.parent.iterdir()} == previous | {work.name}, "host attempt gap")
    for name in previous:
        regular(work.parent / name / "request.json")
    v.ledger(remote.parent, previous)
    directory(alias.parent)
    if previous:
        require(alias.is_symlink() and alias.readlink() == out, "wrong training volume")
        last = work.parent / f"{int(work.name)-1:03d}"
        require(
            v.read(last / "closed.json")["status"] == "job_succeeded",
            "unclean restart",
        )
    else:
        require(not os.path.lexists(alias), "previous results")


def command(args):
    """Translate only the current ops.submit argv. Never submit or run the result."""
    shell, script, folder, store, data, pin = args
    work, private, pilot = map(Path, (folder, store, data))
    root = shared(pilot)
    require(
        shell == "bash"
        and isinstance(pin, str)
        and pin
        and os.pathsep not in str(root)
        and not (root.is_relative_to(private) or private.is_relative_to(root)),
        "unexpected operation",
    )
    m, spec, review, ticket = v.materials(work, private, pilot, pin, mounted=False)
    rid = recipe.validate(spec)
    cfg = recipe.Recipe(**spec["config"])
    source = private / "release" / m["commit"]
    require(
        script == str(source / v.ICML / "ops/worker.sh")
        and spec["teacher"] == matrix.TEACHER
        and review["teacher"] == matrix.TEACHER_DIGEST,
        "wrong source or teacher",
    )
    v.active(root, pilot)
    require(root.resolve() == root, "redirected mount")
    remote = root / "ledger" / rid / work.name
    alias = private / "results" / rid
    out = root / "results" / rid
    _attempt(work, remote, alias, out)
    v.output(out, work.name, spec, review)
    train.preflight(cfg, out.parent, review)
    teacher = v.teacher((private / matrix.TEACHER).parent, review["teacher"], mounted=False)
    require(ops.check_inputs(private, pilot, spec) == m["inputs"], "changed inputs")

    root.parent.mkdir(mode=0o700, exist_ok=True)
    _mkdir(root)
    for sub in ("locks", "ledger", "results", "release"):
        _mkdir(root / sub)
    code = root / "release" / m["commit"]
    _release(source, code, m["release"])
    _teacher(teacher, (root / matrix.TEACHER).parent, review["teacher"])
    _ticket(ticket, _mkdir(root / "locks" / recipe.VERSION) / ticket.name)
    _mkdir(remote.parent)

    def populate(folder):
        for name in v.FILES:
            _copy(work / name, folder / name)
            require(v.sha(work / name) == v.sha(folder / name), "changed admission files")

    _stage(remote, populate)
    v.mounted(remote, root, pilot, pin, code)
    launch = bind(worker.launch, REPO=code)
    argv, minutes = launch(remote, root, pilot, pin)
    require(
        minutes == review["minutes"][rid]
        and argv
        == [
            "torchrun",
            "--standalone",
            "--nnodes=1",
            "--nproc-per-node=8",
            "--max-restarts=0",
            "--module",
            "state_loop.train",
            "--config",
            str(remote / "config.json"),
            "--teacher",
            str(root / matrix.TEACHER),
            "--data",
            str(pilot),
            "--out",
            str(out),
        ],
        "unexpected worker arguments",
    )
    if work.name == "001":
        alias.symlink_to(out, target_is_directory=True)
    require(alias.is_symlink() and alias.readlink() == out, "wrong result alias")
    v.active(private, pilot)
    return shlex.join(
        [
            "bash",
            str(code / v.ICML / "state_mount/worker.sh"),
            str(remote),
            str(root),
            str(pilot),
            pin,
        ]
    )
