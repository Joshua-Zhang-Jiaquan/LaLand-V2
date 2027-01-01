"""Private synthetic pairs with a NumPy-only authenticated loader."""

from hashlib import sha256
import io
import json
import math
import os
from pathlib import Path
import stat

from .protocol import SCHEMA, SPLITS, identity, need

__all__ = ["load", "SPLITS"]


def _canonical(record):
    return (
        json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def _header(key):
    """Use the registered shape to frame the data. Never trust a shape from the file."""
    import numpy as np

    dtype, shape = SCHEMA[key]
    output = io.BytesIO()
    np.lib.format.write_array_header_1_0(
        output, dict(descr=dtype, fortran_order=False, shape=shape)
    )
    return output.getvalue()


def _check(arrays, audit):
    import numpy as np

    need(set(arrays) == set(SCHEMA), "incomplete arrays")
    for k, (dtype, shape) in SCHEMA.items():
        x = arrays[k]
        need(
            type(x) is np.ndarray
            and x.dtype.str == dtype
            and x.shape == shape
            and x.flags.c_contiguous
            and np.isfinite(x).all(),
            "invalid feature or label array",
        )
    a, b = arrays["bits"].T
    labels = arrays["labels"]
    need(
        (arrays["bits"] <= 1).all()
        and np.array_equal(a == b, labels)
        and np.array_equal(labels, np.tile([1, 0, 0, 1], 288)),
        "wrong selected page labels or quartet order",
    )
    need(
        type(audit) is dict
        and set(audit) == {"quartets", "replayed_scores", "max_error"}
        and type(audit["quartets"]) is int
        and audit["quartets"] == 288
        and type(audit["replayed_scores"]) is int
        and audit["replayed_scores"] == 192
        and type(audit["max_error"]) is dict
        and set(audit["max_error"]) == {"permutation", "future", "no_memory"}
        and all(type(v) is float and 0 <= v <= 2e-5 for v in audit["max_error"].values()),
        "missing or failed capture controls",
    )


def _read(path, maximum):
    mode = path.lstat()
    need(
        stat.S_ISREG(mode.st_mode)
        and stat.S_IMODE(mode.st_mode) == 0o600
        and mode.st_uid == os.geteuid()
        and mode.st_nlink == 1
        and 0 < mode.st_size <= maximum,
        "expected one private regular file",
    )
    return path.read_bytes()


def load(root, expected):
    """Verify the externally pinned private capture and return immutable NumPy arrays."""
    import numpy as np

    root = Path(root)
    names = {key + ".npy" for key in SCHEMA}
    need(
        root.resolve(strict=True) == root
        and root.is_dir()
        and stat.S_IMODE(root.stat().st_mode) == 0o700
        and root.stat().st_uid == os.geteuid()
        and {p.name for p in root.iterdir()} == names | {"manifest.json"},
        "unexpected capture directory",
    )
    raw = _read(root / "manifest.json", 8192)
    need(sha256(raw).hexdigest() == expected, "wrong capture commitment")
    manifest = json.loads(raw)
    need(
        type(manifest) is dict
        and set(manifest) == {"identity", "files", "audit"}
        and _canonical(manifest) == raw
        and _canonical(manifest["identity"]) == _canonical(identity())
        and type(manifest["files"]) is dict
        and set(manifest["files"]) == names,
        "changed source, protocol or file list",
    )
    arrays = {}
    for key, (dtype, shape) in SCHEMA.items():
        name = key + ".npy"
        header = _header(key)
        size = len(header) + np.dtype(dtype).itemsize * math.prod(shape)
        blob = _read(root / name, size)
        need(
            len(blob) == size
            and blob.startswith(header)
            and sha256(blob).hexdigest() == manifest["files"][name],
            "array length, type or checksum mismatch",
        )
        arrays[key] = np.frombuffer(blob, dtype=dtype, offset=len(header)).reshape(shape)
    _check(arrays, manifest["audit"])
    return arrays


def _fresh(root):
    need(
        root.is_absolute()
        and root.parent.resolve(strict=True) == root.parent
        and root.parent.is_dir()
        and not os.path.lexists(root),
        "use a fresh absolute output directory",
    )


def _write(root, arrays, audit, proof):
    _check(arrays, audit)
    _fresh(root)
    created = []

    def put(name, data):
        path = root / name
        with path.open("xb") as f:
            created.append(path)
            os.fchmod(f.fileno(), 0o600)
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        return sha256(data).hexdigest()

    root.mkdir(mode=0o700)
    try:
        root.chmod(0o700)
        files = {}
        for key in SCHEMA:
            name = key + ".npy"
            files[name] = put(name, _header(key) + arrays[key].tobytes())
        pin = put("manifest.json", _canonical(dict(identity=proof, files=files, audit=audit)))
        restored = load(root, pin)
        need(all(restored[k].tobytes() == arrays[k].tobytes() for k in SCHEMA), "failed readback")
        return pin
    except BaseException:
        for path in reversed(created):
            path.unlink()
        root.rmdir()
        raise
