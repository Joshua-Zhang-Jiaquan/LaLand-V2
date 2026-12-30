"""Independent matrix, projection and logical archive counts for the 1B row study."""

from hashlib import sha256
import json
from pathlib import Path


EVIDENCE = Path(__file__).resolve().parents[1] / "selective_replay/evidence.json"
RECEIPT = "43338cb5e7eb2419544ad54b2a4f573b67f9398a8a53c92465467a3c1a447f31"
SEGMENT, BLOCK, PAGE, TILE = 4096, 32, 16, 256
HEADS, KV_HEADS, WIDTH = 24, 4, 64
KV = KV_HEADS * WIDTH
SCHEDULES = ("native", "cast", "head", "both")


def _products(decoder, active):
    """Count one forward and the removable inner layer and vocabulary replays."""
    d, ff, embed, vocab = HEADS * WIDTH, 4096, 512, 248070
    latent, pointer = 256, 64
    enc = 20 if decoder == "diffusion" else 0

    def mm(left, right, rows=SEGMENT):
        return 2 * rows * left * right

    # Positive and negative key features contract with values and a mass column.
    read = mm(2 * WIDTH, WIDTH + 1, SEGMENT * HEADS)
    write = mm(2 * WIDTH, WIDTH + 1, SEGMENT * KV_HEADS)
    projections = mm(d, d + 2 * KV) + mm(d, d) + mm(d, 2 * ff)
    down = mm(ff, d)
    # Each exact read has a score and a value product. The causal mask
    # changes the entries of the rectangular products, preserving their sizes.
    encoder = projections + read + write + 2 * mm(d, BLOCK)
    body = projections + read + 2 * mm(d, BLOCK + 3 * PAGE)
    # Non-reentrant layer replay stops after saving the inputs of down.
    layer_replay = enc * encoder + (36 - enc) * body

    # Both embeddings, K/V projection, page writes and two promoted pages
    # per block, followed by the plan query, summary read and plan output.
    bank = 2 * mm(embed, d) + mm(d, 2 * KV) + 2 * write + 2 * mm(d, d) + read
    # Each local round has a condition, QKV, two associative products, output
    # and gate/up/down. The exact-value projection runs once per block.
    cell = (1 + 3 + 2 + 1 + 4 + 2) * mm(latent, latent)
    state = mm(d, latent) + mm(KV, latent, SEGMENT // BLOCK) + 2 * cell + mm(latent, d)
    copy = mm(KV, pointer) + mm(d, pointer) + mm(d, 1) + mm(pointer, 2 * PAGE)
    head = mm(d, embed, active) + mm(embed, vocab, active)
    forward = layer_replay + 36 * down + bank + state + copy + head
    return forward, layer_replay, head


def _anchor(decoder, active):
    raw = EVIDENCE.read_bytes()
    if sha256(raw).hexdigest() != RECEIPT:
        raise ValueError("changed one-segment evidence")
    group = json.loads(raw)["metadata"][decoder]
    forward, layers, head = _products(decoder, active)
    # Every counted product has two differentiable operands here. The segment
    # replay traverses all these products once, in addition to both adjoints.
    backward = 3 * forward + layers + head
    for name in SCHEDULES:
        item = group[name]
        kept = (head if name in ("head", "both") else 0) + (layers if name == "both" else 0)
        expected = dict(
            decoder=decoder,
            schedule=name,
            size="1b",
            segment=SEGMENT,
            positions=SEGMENT,
            group=16,
            outer_checkpoint=False,
            active_targets=active,
            stream_ce=TILE,
            forward_matrix_flops=forward,
            backward_matrix_flops=backward - kept,
            matrix_flops=forward + backward - kept,
        )
        if any(type(item.get(k)) is not type(v) or item[k] != v for k, v in expected.items()):
            raise ValueError("inconsistent one-segment matrix accounting")
    native = group["native"]
    return native["forward_matrix_flops"], native["backward_matrix_flops"], layers, head


def expect(decoder, segments, schedule):
    """Predict the complete row within one group of at most sixteen segments.

    Carrying history changes the scans, postings, gathers and chunk merges.
    These add no matrix products. Count the final logical archive once.
    """
    if (
        type(decoder) is not str
        or decoder not in ("diffusion", "ar")
        or type(segments) is not int
        or segments not in (1, 4, 16)
        or type(schedule) is not str
        or schedule not in SCHEDULES
    ):
        raise ValueError("unsupported row shape or schedule")
    active = SEGMENT // 2 if decoder == "diffusion" else SEGMENT
    forward, backward, layers, head = _anchor(decoder, active)
    keep_head = schedule in ("head", "both")
    if keep_head:
        backward -= head
    if schedule == "both":
        backward -= layers
    tiles = active // TILE * segments
    # Every tile is revisited by segment replay. An inner CE checkpoint
    # adds one further visit. A cached cast spans all segments in this row.
    replay = tiles if keep_head else 2 * tiles
    tokens = SEGMENT * segments
    return dict(
        forward_matrix_flops=forward * segments,
        backward_matrix_flops=backward * segments,
        matrix_flops=(forward + backward) * segments,
        forward_casts=tiles if schedule == "native" else 1,
        replay_casts=replay if schedule == "native" else 0,
        forward_tiles=tiles,
        replay_tiles=replay,
        # One BF16 key and value for each K/V channel and one int32 ID per token.
        kv_bytes=tokens * 2 * KV * 2,
        raw_bytes=tokens * 4,
        # Two 18-bit namespaces, each storing three int32 page indices per bucket.
        index_bytes=2 * (1 << 18) * 3 * 4,
    )
