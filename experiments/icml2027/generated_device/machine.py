"""One local NCCL group on eight H100 devices. No scheduler or data access."""

from math import isclose
from pathlib import Path
import shutil

from vocab_qualify.protocol import check


def capacity():
    # Include worst-case tmpfs backing in the node-wide minimum, also on overlayfs.
    check(shutil.disk_usage("/tmp").free >= 50 * 2**30, "insufficient scratch space")
    host = next(
        int(s.split()[1]) * 1024
        for s in Path("/proc/meminfo").read_text().splitlines()
        if s.startswith("MemAvailable:")
    )
    mounts = (
        ("/sys/fs/cgroup", "memory.max", "memory.current"),
        ("/sys/fs/cgroup/memory", "memory.limit_in_bytes", "memory.usage_in_bytes"),
    )
    for base, cap, used in mounts:
        root = Path(base)
        if (root / cap).exists():
            limit = (root / cap).read_text().strip()
            if limit != "max":
                host = min(host, int(limit) - int((root / used).read_text()))
    check(
        host >= 64 * 2**30,
        "host memory too low for checkpoint and worst-case witnesses",
    )


def devices(device):
    from torch import cuda
    from training import train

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
