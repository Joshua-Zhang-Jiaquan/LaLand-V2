"""Integer cycle-four matrix and checkpoint accounting. No model dependencies."""

from dataclasses import dataclass

from efficiency_v4.cost import ROLES, STAGES, check

SEGMENT, GROUP, TILE = 4096, 16, 256
WIDTHS = tuple(stage.width for stage in STAGES[1:])


@dataclass(frozen=True)
class Rates:
    """All terms per physical position except head, charged per active target."""

    prefill: int
    body: int
    read: int
    head: int
    derivative: int
    inner: int
    causal_layers: int
    packed_inner: int


def rates(arm, *, cpu=False):
    """Match training.execution on 200M or stream_c4.audit's tiny mm/bmm counter."""
    check(arm in ROLES, "unknown reader")
    if cpu:
        d, h, k, e, vocab = 32, 8, 16, 16, 96
        high, low, wide, narrow = 2, 2, 64, 64
    else:
        d, h, k, e, vocab = 640, 64, 128, 256, 248070
        high, low, wide, narrow = 20, 8, 2048, 1856
    w = d // 4
    encoder = high if arm[0] == "H" else 0
    # Count the rectangular padded local attention. The tiny mm/bmm counter
    # omits fused attention and biased addmm in forward and replay.
    sdpa = 0 if cpu else 4 * k * (256 + 128 - 1)
    local = 10 * d * k + sdpa
    embed = 2 * e * d
    state = 4 * k * (h + 1)
    linear = 4 * d * (h + 1)

    def layer(ffn, clean):
        projections = 2 * d * (2 * d + 2 * k + 3 * ffn)
        bank = 4 * d * (32 if clean else 80)
        return projections + linear + bank + (state if clean else 0)

    writer = local + encoder * layer(wide, True)
    decoder = (high - encoder) * layer(wide, False) + low * layer(narrow, False)
    prefill = embed + writer + 4 * d * k + state
    plan = 4 * d * d + linear + state  # includes subtraction of the two older writes
    # Two projections, three-page key (48 lanes per 32 slots), one cell.
    shared = 4 * w * d + 3 * k * k + 26 * w * w
    read = 6 * k * w + 4 * k * (h + 1) + 4 * k * 48 + 6 * w
    transfer = 2 * 2 * 16 * 16
    pointer = 2 * 64 * (d + k + 32) + transfer
    biased = 2 * d * (1 + 33 + 1)
    body = prefill + plan + shared + int(arm[1]) * read + embed + decoder + pointer
    if not cpu:
        body += biased
    # In the derivative the biased projections use mm even on the tiny path.
    # The offset features are discrete, so transfer has one derivative.
    derivative = 2 * (body + (biased if cpu else 0)) - transfer + sdpa // 2
    # Non-reentrant checkpoint early stop before the last projection.
    inner = writer + decoder - 2 * d * (k + wide * high + narrow * low)
    # Packed 200M keeps local and either 11 encoder or 12 relocated decoder layers.
    packed = (
        0
        if cpu
        else inner
        - (local - 2 * d * k)
        - (11 if encoder else 12) * (layer(wide, bool(encoder)) - 2 * d * wide)
    )
    return Rates(
        prefill, body, read, 2 * e * (d + vocab), derivative, inner, high + low - encoder, packed
    )


def phases(r, positions, targets, outer_positions=0, outer_targets=0):
    """Disjoint streamed matrix counts. Remove only inner or outer for the controls."""
    head = r.head * targets
    return dict(
        forward=r.body * positions + head,
        backward=r.derivative * positions + 2 * head,
        segment=r.body * positions + head,
        inner=r.inner * positions + head,
        outer=r.body * outer_positions + r.head * outer_targets,
    )


def trace(arm, width, answer_count, *, outer="omit_last_per_group"):
    """Predict logical matrix totals of one ordinary streamed 16-row update."""
    check(type(width) is int and width in WIDTHS, "unknown streamed width")
    check(type(answer_count) is int and 64 <= answer_count <= 4 * 16 * 22, "bad answer count")
    check(outer in ("omit_last_per_group", "full_outer", "bypass_outer"), "bad replay mode")
    extra = 0
    if width > SEGMENT * GROUP and outer != "bypass_outer":
        extra = width if outer == "full_outer" else width - width // GROUP
    return phases(
        rates(arm),
        16 * width,
        12 * width + answer_count,
        16 * extra,
        12 * extra + (answer_count if extra == width else 0),
    )


def calls(layers, cuts, extra, ce, extra_ce, *, joint, retain):
    """Segment entries, target lookups and mask calls. Accept sums across rows."""
    fills = layers * (1 if joint else 2)
    result = {}
    for backward in (False, True):
        visits = cuts + (extra if backward else 0)
        inner = int(backward and not retain)
        result["backward" if backward else "forward"] = dict(
            segment=visits,
            ce=ce * (1 + inner) + (extra_ce if backward else 0),
            nonzero=0 if joint else visits,
            views=visits if joint else 0,
            layouts=visits if joint else 0,
            score_fill=(visits + inner * cuts) * fills,
            gradient_fill=(cuts * fills if backward else 0),
        )
    return result


def diagnose(arm, width, matrix_flops):
    """Identify a compatible second-update scenario from an already reviewed total."""
    from continuity import TASKS

    check(type(matrix_flops) is int and matrix_flops > 0, "expected a positive matrix count")
    check(type(width) is int and width in WIDTHS, "unknown streamed width")
    first = next(s.start for s in STAGES if s.width == width)
    math_rows = sum(TASKS[(first * 4 + j) % 20] == "math" for j in range(4))
    low = (4 - math_rows) * 64 + math_rows * 16
    high = (4 - math_rows) * 64 + math_rows * 352
    options = (
        ("omit_last_per_group", "full_outer", "bypass_outer")
        if width > SEGMENT * GROUP
        else ("bypass_outer",)
    )
    possible = []
    for name in options:
        base = sum(trace(arm, width, low, outer=name).values())
        slope = rates(arm).head * (6 if name == "full_outer" else 5)
        labels, rest = divmod(matrix_flops - base, slope)
        if rest == 0 and 0 <= labels <= high - low:
            possible.append(
                dict(
                    step=first + 1,
                    scenario=name if len(options) > 1 else "one_group",
                    implied_answers=low + labels,
                )
            )
    check(len(possible) == 1, "matrix total inconsistent or ambiguous")
    return possible[0]
