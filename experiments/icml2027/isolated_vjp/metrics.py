"""Host-only comparison of finite contiguous FP32 observations."""
from hashlib import sha256
from struct import pack

CHUNK = 1 << 16


def snapshot(arrays):
    import numpy as np

    if not arrays:
        raise ValueError("empty observation")
    h = sha256()
    for x in arrays:
        if (x.dtype != np.float32 or not x.flags.c_contiguous or not x.size
                or not np.isfinite(x).all()):
            raise ValueError("expected a nonempty contiguous finite FP32 observation")
        h.update(pack("<Q", x.ndim))
        h.update(pack(f"<{x.ndim}Q", *x.shape))
        h.update(memoryview(x).cast("B"))
    return h.digest(), arrays


def errors(reference, *samples):
    """Use the first sample as the denominator for every element in each comparison."""
    import numpy as np

    if not samples:
        raise ValueError("missing comparison")
    first, arrays = reference
    same = True
    absolute = fraction = 0.
    for digest, current in samples:
        if digest == first:
            continue
        same = False
        for x, y in zip(arrays, current, strict=True):
            if x.shape != y.shape:
                raise ValueError("changed observation shape")
            a, b = x.reshape(-1), y.reshape(-1)
            for start in range(0, a.size, CHUNK):
                part = slice(start, start + CHUNK)
                delta = np.abs(np.subtract(b[part], a[part], dtype=np.float64))
                limit = 1e-5 + 0.002 * np.abs(a[part], dtype=np.float64)
                absolute = max(absolute, float(delta.max()))
                fraction = max(fraction, float((delta / limit).max()))
    return dict(hash_equal=same, max_abs=absolute, max_fraction=fraction)
