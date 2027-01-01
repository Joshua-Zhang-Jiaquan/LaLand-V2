"""One local NCCL group on eight H100 devices. No scheduler or data access."""

from math import isclose
import os
from pathlib import Path
import re
import shutil

from vocab_qualify.protocol import check

_PROC = Path("/proc")


def _path(text):
    path = Path(text)
    check(
        path.anchor == "/"
        and str(path) == text
        and ".." not in path.parts
        and "\0" not in text,
        "unsafe cgroup path",
    )
    return path


def _mount_path(text):
    # mountinfo quotes spaces, tabs, newlines and backslashes as octal.
    check(not re.search(r"\\(?!(?:040|011|012|134))", text), "invalid mount escape")
    return _path(re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), text))


def _membership():
    groups = {}
    for line in (_PROC / "self/cgroup").read_text().splitlines():
        number, controllers, member = line.split(":", 2)
        check(number.isdecimal(), "invalid cgroup hierarchy")
        if number == "0" and not controllers:
            kind = "cgroup2"
        elif "memory" in controllers.split(",") and number != "0":
            kind = "cgroup"
        else:
            continue
        check(kind not in groups, "duplicate memory hierarchy")
        groups[kind] = _path(member)
    check(groups, "missing process memory hierarchy")
    # In hybrid mode a controller bound to v1 cannot also govern memory in v2.
    kind = "cgroup" if "cgroup" in groups else "cgroup2"
    return kind, groups[kind]


def _levels(kind, member):
    """Find the calling process, including bind mounts and namespaced roots."""
    pid = str(os.getpid())
    found = False
    for line in (_PROC / "self/mountinfo").read_text().splitlines():
        left, right = line.split(" - ", 1)
        fs, _, options = right.split()[:3]
        if fs != kind or (fs == "cgroup" and "memory" not in options.split(",")):
            continue
        root, mount = map(_mount_path, left.split()[3:5])
        # A private cgroup namespace may report membership relative to /
        # even though this mount exposes only a subtree. Prove either mapping.
        for base in dict.fromkeys((root, Path("/"))):
            if not member.is_relative_to(base):
                continue
            leaf = mount / member.relative_to(base)
            procs = leaf / "cgroup.procs"
            check(
                leaf.resolve() == leaf and not procs.is_symlink(), "redirected cgroup"
            )
            if not procs.is_file():
                continue
            with procs.open() as stream:
                if not any(line.strip() == pid for line in stream):
                    continue
            found = True
            while True:
                yield leaf, leaf == mount and root == Path("/")
                if leaf == mount:
                    break
                leaf = leaf.parent
            # Check any wider alias too. Ancestors hidden on every mount
            # still need independent host-side headroom checks.
            break
    check(found, "cannot locate worker memory cgroup")


def _bytes(value):
    check(value.isascii() and value.isdecimal(), "invalid cgroup memory counter")
    return int(value)


def _available():
    entries = re.findall(
        r"^MemAvailable:[ \t]+([0-9]+)[ \t]+kB$", (_PROC / "meminfo").read_text(), re.M
    )
    check(len(entries) == 1, "missing or ambiguous host memory")
    available = int(entries[0]) * 1024
    kind, member = _membership()
    v2 = kind == "cgroup2"
    for folder, root in _levels(kind, member):
        cap = folder / ("memory.max" if v2 else "memory.limit_in_bytes")
        current = folder / ("memory.current" if v2 else "memory.usage_in_bytes")
        check(
            not cap.is_symlink() and not current.is_symlink(),
            "redirected memory counter",
        )
        if v2 and not cap.exists() and not current.exists():
            # The real v2 root and subtrees without the memory controller
            # have no local counters. Their visible ancestors still count.
            controllers = folder / "cgroup.controllers"
            check(
                controllers.is_file()
                and not controllers.is_symlink()
                and (root or "memory" not in controllers.read_text().split()),
                "missing v2 memory controls",
            )
            continue
        check(cap.is_file() and current.is_file(), "incomplete memory controls")
        usage = _bytes(current.read_text().strip())
        limit = cap.read_text().strip()
        if v2 and limit == "max":
            continue
        available = min(available, _bytes(limit) - usage)
    check(_membership() == (kind, member), "worker changed memory hierarchy")
    return available


def host_capacity():
    check(_available() >= 64 * 2**30, "host memory too low for generated measurement")


def capacity():
    # Include worst-case tmpfs backing in the node-wide minimum, also on overlayfs.
    check(shutil.disk_usage("/tmp").free >= 50 * 2**30, "insufficient scratch space")
    host_capacity()


def leader_write(group, write):
    """Fence each rank-zero callback, including a failed write or pause signal."""
    leader = group.get_rank() == 0
    done = [False]
    error = None
    if leader:
        try:
            write()
            done[0] = True
        except Exception as exc:
            error = exc
    # All ranks use the current device. This is outside optimizer timings.
    group.broadcast_object_list(done, src=0)
    if done[0] is not True:
        raise RuntimeError("rank zero could not commit the observation") from error


def full_board(name, capacity):
    """Apply the same hardware class at rank startup and in offline replay."""
    return (
        type(name) is str
        and name.startswith("NVIDIA H100")
        and "MIG" not in name.upper()
        and type(capacity) is int
        and 75 << 30 <= capacity <= 81 << 30
    )


def qualified(device, cuda):
    check(
        full_board(
            cuda.get_device_name(device),
            cuda.get_device_properties(device).total_memory,
        )
        and cuda.get_device_capability(device) == (9, 0)
        and cuda.is_bf16_supported(including_emulation=False)
        and cuda.get_allocator_backend() == "native",
        "expected a full H100 80GB with native BF16 and native allocator",
    )


def devices(device):
    from torch import cuda
    from training import train

    qualified(device, cuda)
    ids = train.gather(str(cuda.get_device_properties(device).uuid))
    check(
        len(ids) == len(set(ids)) == 8 and all(v and v != "None" for v in ids),
        "duplicate or missing physical devices",
    )
    fraction = cuda.get_per_process_memory_fraction(device)
    check(isclose(fraction, 0.947, rel_tol=0, abs_tol=1e-7), "wrong allocator cap")
    return train.consensus(
        dict(
            model=cuda.get_device_name(device),
            count=len(set(ids)),
            capacity=cuda.get_device_properties(device).total_memory,
            allocator=0.947,
        )
    )
