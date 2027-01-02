"""Causal prefix ridge reads and two post-prompt association controls."""

import numpy as np

import prefix_ridge as ridge
from prefix_ridge import _array, _need, reference

__all__ = ("MODES", "trace")

MODES = ("C1", "C2", "C4", "C8", "E", "P", "L", "R")
_N, _D, _SUFFIX, _WIDTH = 16384, 64, 256, 4096
_START, _OLD = _N - _SUFFIX, _N - _WIDTH
_ATOL = 1.e-10
_EPS = 16 * np.finfo(np.float64).eps
_STEPS = (1, 2, 4, 8)


def _cg(q, gram, n):
    """One unpreconditioned trajectory with snapshots at 1, 2, 4 and 8.

    Preserve the original arithmetic through step two. Before forming
    directions 3 through 8, remove roundoff along the normalized earlier
    residuals twice. Those projections vanish in exact arithmetic. Stop on
    the original relative squared-residual threshold and hold that iterate.
    """
    scale = len(q) / max(n, len(q))
    r = p = q
    rr = q @ q
    stop = _EPS**2 * rr
    history = np.empty((7, len(q)))
    z = np.zeros_like(q)
    out = {}
    for step in range(1, 9):
        if rr > stop:
            gp = .25 * p + scale * (gram @ p)
            alpha = rr / (p @ gp)
            z = alpha * p if step == 1 else z + alpha * p
            if step < 8:
                history[step-1] = r / np.sqrt(rr)
                r = r - alpha * gp
                if step >= 2:
                    basis = history[:step]
                    for _ in range(2):
                        r -= (basis @ r) @ basis
                previous, rr = rr, r @ r
                if rr > stop:
                    p = r + (rr / previous) * p
        if step in _STEPS:
            out[f"C{step}"] = z
    return out


def _rotated(memory, keys, words, shift):
    """Bind already committed keys to chronological words. No second Gram or count."""
    _need(memory.n == len(keys) == len(words) == _START, "expected the committed prompt")
    positions = np.arange(_START, dtype=np.int32)
    source = positions.copy()
    source[:_OLD] = (positions[:_OLD] + shift) % _OLD
    slots = memory._slot[words]
    latest = np.full(memory._used, -1, np.int32)
    np.maximum.at(latest, slots, positions)
    sums = np.zeros_like(memory._sum)
    last = np.zeros_like(memory._last)
    for start in range(0, _START, 1024):
        rows = slice(start, start + 1024)
        np.add.at(sums, slots[rows], keys[source[rows]])
    last[:len(latest)] = keys[source[latest]]
    return sums, last


def _signals(out, ids, memory, rotated, directions):
    slot = memory._slot[ids]
    seen = slot >= 0
    live = slot[seen]
    count = memory._count[live]
    root = np.sqrt(count.astype(np.float64))
    original = memory._sum[live], memory._last[live]
    for name in (*MODES[:5], "L", "R"):
        if name in rotated:
            sums, last = (a[live] for a in rotated[name])
        else:
            sums, last = original
        z = directions[name]
        mass = sums @ z
        f = out[name]
        f[seen, 0] = mass / root
        f[seen, 1] = mass / count
        f[seen, 2] = last @ z


def _projected(keys, q):
    """Independent Galerkin solves with twice-orthogonalized true residuals.

    Rebuild G from the committed keys. Avoid an ill-conditioned matrix of
    powers of G and never complete a rank-deficient basis arbitrarily.
    """
    n, d = keys.shape
    g = .25 * np.eye(d) + (d / max(n, d)) * (keys.T @ keys)
    basis = np.empty((d, 0))
    z = np.zeros_like(q)
    threshold = _EPS * np.linalg.norm(q)
    out = {}
    for step in range(1, 9):
        residual = q - g @ z
        for _ in range(2):
            residual -= basis @ (basis.T @ residual)
        length = np.linalg.norm(residual)
        if length > threshold:
            basis = np.column_stack((basis, residual / length))
            z = basis @ np.linalg.solve(basis.T @ g @ basis, basis.T @ q)
        if step in _STEPS:
            out[f"C{step}"] = z
    return out


def _difference(a, b):
    _need(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(),
          "invalid verification arrays")
    return float(np.max(np.abs(a - b), initial=0.))


def _verify(keys, words, q, ids, memory, directions, signals):
    """One independent direct prefix, including words absent from the list."""
    projected = _projected(keys, q)
    full = reference.solve(keys, words, q, ids)
    short = reference.solve(keys[_OLD:], words[_OLD:], q, ids)["full"]
    exact = full["full"][0]
    projected.update(E=exact, P=short[0], L=exact, R=exact)
    direct = max(_difference(directions[k], projected[k]) for k in MODES)
    before = np.arange(len(keys))
    orders = {}
    for name, amount in (("L", -_WIDTH), ("R", _WIDTH)):
        order = before.copy()
        order[:_OLD] = np.roll(before[:_OLD], amount)
        orders[name] = order
    expected = {k: np.zeros((len(ids), 3)) for k in MODES}
    for i, word in enumerate(ids):
        found = np.flatnonzero(words == word)
        for k in MODES:
            loc = found[found >= _OLD] if k == "P" else orders.get(k, before)[found]
            if len(loc):
                z = projected[k]
                total = z @ keys[loc].sum(axis=0)
                expected[k][i] = total / np.sqrt(len(loc)), total / len(loc), z @ keys[loc[-1]]
    direct = max(direct, *(_difference(signals[k], expected[k]) for k in MODES))

    # Both the frozen read and its QR reference must still match K, T and E.
    compatible = _difference(signals["P"], short[1])
    original = memory.read(q, ids, ridge.MODES)
    for k, old in (("C1", "one"), ("C2", "two"), ("E", "full")):
        for v, f in (original[old], full[old]):
            compatible = max(compatible, _difference(directions[k], v), _difference(signals[k], f))
    _need(direct <= _ATOL, "direct residual or association discrepancy")
    _need(compatible <= _ATOL, "original ridge discrepancy")
    return direct, compatible


def trace(keys, words, ptr, candidates, *, check=None):
    """Read each final position before committing its word and unmodified key.

    Inputs are 16,384 normalized 64-vectors and aligned int32 words, with
    257 int32 offsets into the unchanged candidate list. P starts at 12,288.
    L and R assign each earlier word the key 4,096 positions ahead or behind
    cyclically in that old span. Both always use the very same E solution.
    Byte fields count persistent arrays only, with both rotations combined.
    Optional check is a zero-based suffix index. Unchecked error fields are zero.
    """
    x = _array(keys, np.float64, 2)
    w = _array(words, np.int32, 1)
    offsets = _array(ptr, np.int32, 1)
    listed = _array(candidates, np.int32, 1)
    _need(x.shape == (_N, _D) and len(w) == _N and len(offsets) == _SUFFIX + 1
          and offsets[0] == 0 and offsets[-1] == len(listed)
          and (offsets[1:] >= offsets[:-1]).all(), "invalid binding geometry")
    _need(check is None or type(check) is int and 0 <= check < _SUFFIX, "invalid check row")
    reference._normalized(x[:_START])
    memory = ridge.Memory.prefill(x[:_START], w[:_START], _SUFFIX)
    short = ridge.Memory.prefill(x[_OLD:_START], w[_OLD:_START], _SUFFIX)
    rotated = {k: _rotated(memory, x[:_START], w[:_START], shift)
               for k, shift in (("L", _WIDTH), ("R", -_WIDTH))}
    signals = {k: np.zeros((len(listed), 3), np.float64) for k in MODES}
    direct = compatible = 0.
    for j, pos in enumerate(range(_START, _N)):
        rows = slice(int(offsets[j]), int(offsets[j+1]))
        ids, q = listed[rows], x[pos]
        reference._normalized(q[None])
        # The frozen read validates all candidate IDs and their uniqueness.
        p, f = short.read(q, ids, ("full",))["full"]
        directions = _cg(q, memory._gram, memory.n)
        exact = ridge._directions(q, memory._gram, memory.n, ("full",))["full"]
        directions.update(E=exact, P=p, L=exact, R=exact)
        current = {k: signals[k][rows] for k in MODES}
        current["P"][:] = f
        _signals(current, ids, memory, rotated, directions)
        if j == check:
            direct, compatible = _verify(x[:pos], w[:pos], q, ids, memory, directions, current)
        word = w[pos]
        memory.append(q, word)
        short.append(q, word)
        slot = memory._slot[word]
        for sums, last in rotated.values():
            sums[slot] += q
            last[slot] = q
    _need(all(np.isfinite(a).all() for a in signals.values()), "nonfinite binding features")
    return signals, dict(full_bytes=memory.nbytes, short_bytes=short.nbytes,
                         rotation_bytes=sum(a.nbytes for pair in rotated.values() for a in pair),
                         checked=int(check is not None), direct_max_error=direct,
                         compatibility_max_error=compatible)
