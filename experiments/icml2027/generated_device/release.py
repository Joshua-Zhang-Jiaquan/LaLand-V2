"""Reproduce one D2 release from authenticated Git objects. No scheduler calls."""

from hashlib import sha256
import os
from pathlib import Path
import re
import runpy
from subprocess import check_output, Popen, PIPE
from tempfile import TemporaryDirectory

from .entry import VERIFY, pin, raw, require

PARTS = ("experiments/hl-block200", "experiments/icml2027")
CHECK = "experiments/icml2027/state_mount/verify.py"
ENTRY = "experiments/icml2027/generated_device/entry.py"
BLOB = re.compile(r"experiments/(icml2027|hl-block200)/[A-Za-z0-9_./-]+\.(py|sh|json)")


def _git(repo):
    return ["git", "--no-replace-objects", "-C", str(repo)]


def members(repo, commit, tree):
    require(pin(commit) and pin(tree), "expected a SHA256 commit and tree")
    git = _git(repo)
    require(
        check_output(git + ["rev-parse", commit + "^{tree}"], text=True).strip()
        == tree,
        "source tree mismatch",
    )
    items = check_output(git + ["ls-tree", "-rz", commit, *PARTS])
    result = {}
    for line in items.decode("utf8").split("\0"):
        if not line:
            continue
        meta, name = line.split("\t")
        if not name.endswith((".py", ".sh", ".json")) or "tests" in name.split("/"):
            continue
        mode, kind, digest = meta.split()
        require(
            mode in ("100644", "100755")
            and kind == "blob"
            and pin(digest)
            and BLOB.fullmatch(name)
            and not {"", ".", ".."}.intersection(name.split("/"))
            and name not in result,
            "unexpected release member",
        )
        result[name] = digest
    require(CHECK in result and ENTRY in result, "missing generated worker")
    return result


def materialize(repo, root, commit, tree, *, expected=None):
    """Write to a new private directory, or compare a fresh build with a prior pin."""
    require(
        root.resolve(strict=True) == root
        and root.is_dir()
        and not root.stat().st_mode & 0o077
        and (expected is None or pin(expected)),
        "use a private source destination and full inventory hash",
    )
    final = root / commit
    items = members(repo, commit, tree)
    require(not os.path.lexists(final), "release already exists")
    lines = []
    with TemporaryDirectory(dir=root) as temp:
        code = Path(temp) / "code"
        code.mkdir(mode=0o700)
        # Request one object at a time. No checkout, filters or local edits enter the build.
        with Popen(
            _git(repo) + ["cat-file", "--batch"], stdin=PIPE, stdout=PIPE
        ) as proc:
            for name, digest in items.items():
                proc.stdin.write((digest + "\n").encode())
                proc.stdin.flush()
                got, kind, length = proc.stdout.readline().decode().split()
                require(
                    got == digest
                    and kind == "blob"
                    and length.isdecimal()
                    and 0 <= int(length) <= 64 << 20,
                    "unexpected Git object",
                )
                body = proc.stdout.read(int(length))
                header = b"blob " + length.encode() + b"\0"
                require(
                    len(body) == int(length)
                    and proc.stdout.read(1) == b"\n"
                    and sha256(header + body).hexdigest() == digest,
                    "Git object bytes changed",
                )
                dst = code / name
                dst.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                with dst.open("xb") as f:
                    os.fchmod(f.fileno(), 0o600)
                    f.write(body)
                lines.append(f"{sha256(body).hexdigest()}  {name}\n")
            proc.stdin.close()
            require(proc.wait() == 0, "incomplete release")
        inventory = "".join(lines).encode()
        seal = sha256(inventory).hexdigest()
        require(expected is None or seal == expected, "changed release inventory")
        with (code / "files.sha256").open("xb") as f:
            os.fchmod(f.fileno(), 0o600)
            f.write(inventory)
        require(raw(code / CHECK) == VERIFY, "changed release verifier")
        runpy.run_path(str(code / CHECK))["inventory"](code, seal)
        require(not os.path.lexists(final), "occupied destination")
        code.rename(final)
    return dict(
        commit=commit,
        tree=tree,
        release=seal,
        entry=raw(final / ENTRY),
        files=len(lines),
    )
