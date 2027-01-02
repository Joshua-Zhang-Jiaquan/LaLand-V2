"""Static D2 cache geometry. No model or allocator is constructed."""

from hashlib import sha256
import json
from pathlib import Path

from replay_work import D, KV, LAYERS, SEGMENT, WIDTH, totals
from stream_geometry.audit import audit

MIB, GIB = 1 << 20, 1 << 30
WIDTHS = (131072, 262144, 524288)
KEYS = ("down", "out", "qkv", "gate_up")
POLICIES = {
    "Down": KEYS[:1], "Down + output": KEYS[:2], "Down + output + QKV": KEYS[:3],
    "Down + gate/up": ("down", "gate_up"), "All four": KEYS,
}
PINS = {
    "arithmetic": "c56ca750775ef5ae5c8126a42e1da1ab3687c8fb242978efd131ef74edc32e7b",
    "timing": "559de73465ecfb3fdd054fa63b9e326336a169eeb79c82fea4323c4a5449ebe1",
}


def _check(condition):
    if not condition:
        raise ValueError("unexpected D2 accounting input")


def _cuts(width):
    _check(type(width) is int and width in WIDTHS)
    return width // SEGMENT


def anchor():
    """Larger of two published graph-only per-card peaks for each constraint."""
    peaks = []
    for mode, pin in PINS.items():
        raw = (Path(__file__).resolve().parents[1] / "graph_device" / (mode + ".json")).read_bytes()
        _check(sha256(raw).hexdigest() == pin)
        s = json.loads(raw)["summary"]
        _check(s["synthetic"] and s["arm"] == "D2" and s["width"] == WIDTH)
        peaks.append(s["memory"])
    capacity, = {m["peak_board_estimate_bytes"] + m["minimum_headroom_bytes"] for m in peaks}
    reserved = max(m["reserved_peak_bytes"] for m in peaks)
    board = max(m["peak_board_estimate_bytes"] for m in peaks)
    # Allocation uses <=, physical board estimate uses strictly <.
    room = min(947 * capacity // 1000 - reserved, (968 * capacity - 1) // 1000 - board)
    _check(room > 0)
    return dict(capacity=capacity, reserved=reserved, board=board, slack=room)


def growth(width):
    """Increment over graph-only 131K. Selected payloads, separate from safety margin."""
    n = _cuts(width)

    def boundary(length):
        parts = audit(length)["shared_archive"]["boundaries"]["bypass_outer"]
        return sum(parts[k] for k in ("kv_bytes", "posting_bytes", "raw_id_bytes"))

    # Charge the two BF16 payload sets added after graph-only, even at 131K.
    weights = sum(D * (2*D + 2*KV + 3*f) for f in LAYERS)
    teacher = sum(D * (2*D + 2*KV + 3*f) for f in LAYERS[:20])
    return dict(additional_weights=2*(weights+teacher),
                boundaries=boundary(width)-boundary(WIDTH),
                hidden=(width-WIDTH)*D*4 + (n-WIDTH//SEGMENT)*4,
                four_teacher_rows=(width-WIDTH)*D*2*4)


def room(width, guard_gib=16):
    """Byte envelope with a hypothetical absolute reserve. No capacity assertion."""
    _check(type(guard_gib) is int and guard_gib >= 0)
    return max(0, anchor()["slack"] - sum(growth(width).values()) - guard_gib * GIB)


def tape():
    """Disjoint subset of materialized activation payloads on the unfused VJP path."""
    t, layers, hidden = SEGMENT, len(LAYERS), sum(LAYERS)
    return {
        "BF16 linear inputs": 2*t*(3*D*layers + hidden),
        "Gate/up and SiLU result": 2*t*3*hidden,
        "FP32 grouped Q": 4*t*D*layers,
        "Two FP32 feature softmaxes": 4*t*2*D*layers,
        "FP32 feature map": 4*t*2*D*layers,
        "FP32 exact keys and values": 4*(t//32)*80*2*KV*layers,
        "FP32 masked scores and probabilities": 4*t*10*80*2*layers,
    }


def slot(cached):
    """One cut, all 28 layers. Number of forward GEMMs, bytes, and removed FLOPs."""
    _check(type(cached) is tuple and cached and all(k in KEYS for k in cached)
           and len(set(cached)) == len(cached))
    weights = columns = 0
    for f in LAYERS:
        shapes = {"down": (f, D), "gate_up": (D, 2*f), "out": (D, D), "qkv": (D, D+2*KV)}
        for op in cached:
            inputs, outputs = shapes[op]
            columns += outputs
            weights += inputs * outputs
    return dict(calls=len(cached)*len(LAYERS), payload=2*SEGMENT*columns,
                flops=2*SEGMENT*weights)


def plan(width, cached, *, copies=2, slots=None):
    """One retained row, two uses per step. Each extra copy reads and writes the payload."""
    n, info = _cuts(width), slot(cached)
    if slots is None:
        slots = n
    _check(type(copies) is int and 0 <= copies <= 2 and type(slots) is int and 0 <= slots <= n)
    retained = slots * info["payload"]
    moves = 2 * copies * retained
    return dict(slots=slots, row=retained, staged=retained + (info["payload"] if moves else 0),
                per_rank_flops=2*slots*info["flops"], per_rank_gemms=2*slots*info["calls"],
                copied=moves, read_write=2*moves)


def slots(width, cached, envelope, *, copies=2):
    """Upper limit on complete segment slots in the envelope before any extra captures."""
    _check(type(envelope) is int and envelope >= 0)
    n = plan(width, cached, copies=copies)["slots"]
    return max(0, min(n, envelope // slot(cached)["payload"] - int(copies > 0)))


def screen():
    """Reconcile with the unchanged generated matrix convention at 131K only."""
    rows = totals()
    original = sum(map(sum, rows.values()))
    removed = rows["Decoder projections"][1]
    _check(removed == 8*plan(WIDTH, KEYS)["per_rank_flops"])
    return dict(total=original, projections=removed, decoder=removed+rows["Decoder attention"][1])
