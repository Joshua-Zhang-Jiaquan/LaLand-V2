"""Matrix work in generated D2, with fixed geometry and causal row ordering."""

from width_work import rates

ARMS = ("P1", "P2", "D1", "D2")


def _check(ok):
    if not ok:
        raise ValueError("unsupported predictive-state trace geometry")


def row(arm, labels, *, tiny=False, native=False):
    """Charge one serial row including the frozen encoder. No time extrapolation."""
    _check(arm in ARMS and type(tiny) is bool and type(native) is bool)
    steps = int(arm[1])
    d, e, group, segment = (32, 16, 2, 64) if tiny else (640, 256, 16, 4096)
    w = d // 4
    baseline = rates("F1", cpu=tiny)
    encoder = rates("H1", cpu=tiny).prefill - baseline.prefill
    cell, clock, target = 26*w*w, 4*w, 2*d*w
    extra = cell * (steps - 1)
    parts = dict(teacher=0, forward=0, derivative=0, segment=0, inner=0, outer=0)
    _check(type(labels) in (tuple, list) and len(labels) > group)
    for j, (n, y) in enumerate(labels):
        _check(type(n) is type(y) is int
               and 0 <= y <= n <= segment and n > 0 and n % 32 == 0
               and (n == segment or j == len(labels) - 1))
        parts["teacher"] += (2*e*d + encoder)*n
        forward = (baseline.body + target + extra)*n + baseline.head*y + steps*clock
        parts["forward"] += forward
        parts["derivative"] += ((baseline.derivative + 2*extra)*n
                                + 2*baseline.head*y + steps*clock)
        parts["segment"] += forward
        # The nonreentrant checkpoint stops before the last segment of
        # each group under the observed CPU pattern, including short tails.
        if native:
            parts["inner"] += baseline.inner*n + baseline.head*y
            if (j + 1) % group and j + 1 < len(labels):
                parts["outer"] += forward
    return parts


def update(arm, native):
    # This represents a generated full update. Every linked row has one
    # 64-label run at the very end. No sparse labels precede the final cut.
    plain = row(arm, [(4096, 4096)]*32, native=native)
    linked = row(arm, [(4096, 0)]*31 + [(4096, 64)], native=native)
    phases = {k: 12*plain[k] + 4*linked[k] for k in plain}
    high, low = sum(plain.values()), sum(linked.values())
    total = sum(phases.values())
    # Four ranks see PP, four see PL or LP. Gradient communication is excluded.
    _check(total == 4*(2*high) + 4*(high+low))
    return dict(phases=phases, total=total, two_plain=2*high, mixed=high+low)


def cell_cost(width=160):
    _check(type(width) is int and width > 0)
    w = width
    # cond, qkv, out, gate_up, down, and the two slot interactions
    factors = (1, 3, 1, 4, 2, 1, 1)
    return dict(weights=11*w*w + 2*w, forward_per_position=2*w*w*sum(factors),
                clock_per_segment=4*w)
