"""Closed-form reconstruction for the two 200M evidence screens.

All counts are logical arithmetic. The batch and widths deliberately describe a
single audited architecture. A different graph needs its own derivation.
"""

WORLD, WIDTH, ROWS, CHUNK = 8, 16_384, 32, 1_024
N = ROWS * WIDTH
D, KV, HEAD, ROUTER, EMBED = 640, 128, 64, 128, 256
ENC_FFN, DEC_FFN, ENC, DEC, KEEP = 2_048, 1_856, 20, 8, 12
VOCAB, TABLE = 248_070, 248_320
BLOCK, PAGE = 32, 16
COPY = 64


def layer(ffn):
    # QKV, attention output, two gated up projections and the FFN down projection.
    return 2 * D * (2 * D + 2 * KV + 3 * ffn)


def parameters(pointer):
    """Number of FP32 elements and number of trainable parameter tensors."""
    # Table, tied projection, slot/BOS/clock, two final norms, bank K/V,
    # planner query/output, router Q/K. Per layer add two norms and gamma.
    count = TABLE * EMBED + D * (EMBED + BLOCK + 1 + 4 + 2 + 2 * KV + 2 * D + 2 * ROUTER)
    count += sum(m * (layer(f) // 2 + 3 * D) for m, f in ((ENC, ENC_FFN), (DEC, DEC_FFN)))
    tensors = 12 + (ENC + DEC) * 7
    if pointer:
        count += COPY * (D + KV + 2 * BLOCK) + BLOCK * BLOCK + D + 1 + BLOCK
        tensors += 8
    return count, tensors


def ce(rows):
    return 2 * rows * EMBED * (D + VOCAB)


def matrices(targets, repeats, pointer):
    """Return BF16 and FP32 arithmetic by phase over all eight GPUs."""

    # Activation replay stops before the last projection of each checkpointed
    # layer. The gradient for the projection needs its inputs, not its output.
    def repeated(ffn):
        return layer(ffn) - 2 * D * ffn

    # Two table projections, K/V write, planner Q/output, page K and block Q.
    base = 2 * D * (2 * EMBED + 2 * KV + 2 * D + ROUTER // PAGE + ROUTER // BLOCK)
    ptr = 2 * ((D + KV) * COPY + D) if pointer else 0
    bf = (ENC * layer(ENC_FFN) + DEC * layer(DEC_FFN) + base + ptr) * N + ce(targets)
    replay_bf = ((ENC - KEEP) * repeated(ENC_FFN) + DEC * repeated(DEC_FFN)) * N + ce(repeats)

    # Positive feature map doubles the head width, last value column tracks mass.
    write = 4 * KV * (HEAD + 1)
    read = 4 * D * (HEAD + 1)
    # The exact encoder partition has one block. The decoder reads that block
    # plus a recent page and two selected pages.
    enc = write + read + 4 * D * BLOCK
    dec = read + 4 * D * (BLOCK + 3 * PAGE)
    # One extra bank write, one two-page removal, one planner read.
    fp = N * (ENC * enc + DEC * dec + 2 * write + read)
    if pointer:
        fp += N * (2 * COPY * 2 * PAGE)
    # The coarse shortlist scores every complete/open region and masks later.
    # Its detached product has no backward. Fine ranking is scalar arithmetic.
    coarse = N // BLOCK * 2 * ROUTER * (WIDTH // (8 * PAGE))
    return {
        "forward": (bf, fp + coarse),
        "backward": (2 * bf, 2 * fp),
        "backward_grad_enabled": (replay_bf, N * ((ENC - KEEP) * enc + DEC * dec)),
    }


def calls(chunks, repeats, pointer):
    """Expected number of BF16 mm, BF16 addmm and FP32 bmm calls."""
    bf = WORLD * (4 * (ENC + DEC) + 7 + 2 * int(pointer)) + 2 * chunks
    add = WORLD if pointer else 0
    fp = WORLD * (4 * ENC + 3 * DEC + 4 + int(pointer))
    return {
        "forward": (bf, add, fp),
        "backward": (2 * (bf + add), 0, 2 * (fp - WORLD)),
        "backward_grad_enabled": (
            WORLD * 3 * (ENC - KEEP + DEC) + 2 * repeats,
            0,
            WORLD * (4 * (ENC - KEEP) + 3 * DEC),
        ),
    }
