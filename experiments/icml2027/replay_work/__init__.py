"""Integer matrix and payload inventory for one full generated 131K replay update."""

from decoder_unit.validate import GPU, shape
from predictive_work import update

D, KV, HEAD, STATE, EMBED = 640, 128, 64, 160, 256
ACTIVE, TABLE, TILE = 248070, 248320, 256
ROWS, WIDTH, SEGMENT, BLOCK = 16, 131072, 4096, 32
POSITIONS = WIDTH * ROWS
CUTS = WIDTH // SEGMENT
PER_RANK = 2 * CUTS
LAYERS = (2048,) * 20 + (1856,) * 8


def _require(ok):
    if not ok:
        raise ValueError("changed generated D2 work contract")


def matrices(ffn):
    """QKV, output, gate/up and down elements in one causal or clean layer."""
    return D * (D + 2*KV) + D*D + 3*D*ffn


def work(plain, linked):
    """Columns are first forward, repeated forward and derivative. All units are FLOPs."""
    _require(type(plain) is type(linked) is int and plain >= 0 and linked >= 0)
    n = (plain + linked) * WIDTH
    labels = plain * WIDTH + linked * 64
    embed = 2 * D * EMBED
    state = 4 * KV * (HEAD + 1)
    linear = 4 * D * (HEAD + 1)
    teacher = embed + 20 * (2*matrices(2048) + state + linear + 4*D*BLOCK)
    decoder = 2 * sum(map(matrices, LAYERS))
    attend = len(LAYERS) * (linear + 4*D*(48 + BLOCK))
    head = 2 * EMBED * (D + ACTIVE)

    # Flat writer and shifted embedding. The padded local attention reconstructs
    # scores in backward. The discrete alignment transfer has only one derivative.
    padded = 4 * KV * (256 + 128 - 1)
    writer = 2*embed + 10*D*KV + padded + 4*D*KV + state
    plan = 4*D*D + linear + state
    fixed = 4*STATE*D + 3*KV*KV + 6*KV*STATE + state + 4*KV*48 + 6*STATE
    transfer = 2 * 2 * 16 * 16
    pointer = 2*64*(D + KV + 32) + 2*D*(1 + 33 + 1) + transfer
    rest = (writer + plan + fixed + pointer) * n
    cell = 2 * 26 * STATE**2 * n
    clock = 2 * 4 * STATE * (n // SEGMENT)
    target = 2 * D * STATE * n

    def twice(f):
        return f, f, 2*f

    return {
        "Frozen encoder": (teacher*n, 0, 0),
        "Decoder projections": twice(decoder*n),
        "Decoder attention": twice(attend*n),
        "Vocabulary projections": twice(head*labels),
        "Two state transitions": (cell + clock, cell + clock, 2*cell + clock),
        "Detached target projection": (target, target, 0),
        "Writer, plan, conditioning and pointer":
            (rest, rest, 2*rest + (padded//2 - transfer)*n),
    }


def totals():
    """Independently reconcile against the pre-graph state_device workload."""
    base = update("D2", native=False)
    rows = work(12, 4)
    first, replay, derivative = map(sum, zip(*rows.values(), strict=True))
    teacher = rows["Frozen encoder"][0]
    _require(base["phases"] == dict(teacher=teacher, forward=first-teacher, derivative=derivative,
                                    segment=replay, inner=0, outer=0))
    _require(first + replay + derivative == base["total"])
    for name, counts in (("two_plain", (2, 0)), ("mixed", (1, 1))):
        _require(sum(map(sum, work(*counts).values())) == base[name])
    return rows


def decoder():
    """One rank, one optimizer step. Count logical tensor calls and payload bytes."""
    blocks = SEGMENT // BLOCK
    hidden = 4 * SEGMENT * D
    state = 4 * blocks * 2 * KV * (HEAD + 1)
    kv = 2 * blocks * 48 * KV
    inputs = hidden + state + 2*kv
    rotary = 2 * 4 * SEGMENT * (HEAD // 2)
    layout = 4*SEGMENT + blocks + blocks * (D//KV) * BLOCK * (48 + BLOCK)
    initial = inputs + rotary + layout
    weights = sum(map(matrices, LAYERS))
    # Three additional trainable vectors per layer, then the final RMS weight.
    grads = 4 * (weights + (3*len(LAYERS)+1)*D)
    count = len(LAYERS)*7 + 1
    spec = shape(GPU)
    _require(spec["input_bytes"] == initial + hidden and spec["parameter_tensors"] == count
             and spec["parameters"] * 4 == grads
             and spec["owned_output_bytes"] == hidden + 4 + inputs + grads)
    return {
        "First graph input copies": (9*PER_RANK, initial*PER_RANK),
        "VJP input copies including upstream": (10*PER_RANK, (initial+hidden)*PER_RANK),
        "Independent hidden and mass clones": (2*PER_RANK, (hidden+4)*PER_RANK),
        "Independent input gradient clones": (4*PER_RANK, inputs*PER_RANK),
        "Independent parameter gradient clones": (count*PER_RANK, grads*PER_RANK),
    }


def vocabulary(mixed):
    """The retained head sees a 256-label tile, a partial tile or one empty call."""
    _require(type(mixed) is bool)
    plain = 2 - int(mixed)
    active = plain*(WIDTH//TILE) + int(mixed)
    empty = (CUTS - 1) * int(mixed)
    scores = (plain * WIDTH + 64*int(mixed)) * ACTIVE
    return dict(active=active, empty=empty, visits=2*(active+empty),
                logits=2*scores*4, table_grad=active*TABLE*EMBED*4,
                table_casts=2, cast_bytes=2*ACTIVE*EMBED*2)


def conversions():
    """Counterfactual per-row reuse of the four matrices per layer only."""
    spans = {"Teacher": (LAYERS[:20], PER_RANK), "Decoder": (LAYERS, 2*PER_RANK)}
    return {name: dict(old=visits*len(widths)*4, cached=2*len(widths)*4,
                       read=(visits-2)*sum(map(matrices, widths))*4,
                       write=(visits-2)*sum(map(matrices, widths))*2,
                       live=2*sum(map(matrices, widths)))
            for name, (widths, visits) in spans.items()}
