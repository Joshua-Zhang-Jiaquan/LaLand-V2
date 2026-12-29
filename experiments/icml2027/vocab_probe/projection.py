"""Independent closed-form counts for published S17/S21 aggregate receipts only."""

import hashlib
import json
import math
from pathlib import Path

WORLD = 8
N = 32 * 16384
V = 248070
D, E, KV = 640, 256, 128
CHUNK = 1024
TILE = 128
POSITION_PROJECTION = 2 * E * (D + V)
BATCH_CHUNK = WORLD * CHUNK
FILES = (
    "s08-pointer-s42.json",
    "s17-lexical-s42.json",
    "s21-local-s42.json",
    "matrix-audit.json",
)


def require(condition):
    if not condition:
        raise ValueError("incompatible public profile")


def body():
    """Matrix work excluding all vocabulary-target contractions."""

    def layer(f):
        return 2 * D * (2 * D + 2 * KV + 3 * f)

    # One negative/positive feature pair per head coordinate. Values carry
    # an additional mass column. Encoder keys cover 32 slots, decoder 80.
    write, read = 4 * KV * 65, 4 * D * 65
    exact_encoder = write + read + 4 * D * 32
    exact_decoder = read + 4 * D * 80
    pointer = 2 * ((D + KV) * 64 + D + 32 * 64)
    # Embeddings, K/V projections, joint planner, correction and copy.
    # Fixed lexical routing bypasses learned query/key and coarse products.
    shared = 2 * D * (2 * E + 2 * KV + 2 * D) + 2 * write + read + pointer
    encoder = layer(2048) + exact_encoder
    decoder = layer(1856) + exact_decoder
    full = 20 * encoder + 8 * decoder + shared
    # Non-reentrant replay stops before each final FFN down projection.
    repeat = 8 * (encoder - 2 * D * 2048) + 8 * (decoder - 2 * D * 1856)
    return (3 * full + repeat) * N


def refiner():
    w = 160
    # Project in and out per position, and one pooled exact read per block.
    projections = 4 * D * w + 2 * KV * w // 32
    # Condition, QKV, output, gated FFN, K^T V and Q(K^T V).
    cell = 2 * w * w * (1 + 3 + 1 + 4 + 2) + 4 * w * w
    return (projections + 2 * cell) * 3 * N


def total(receipt):
    profile = receipt["profiles"][0]
    timing, cost = profile["profile"], profile["cost"]
    require(
        receipt["world"] == cost["world"] == WORLD
        and receipt["seed"] == receipt["recipe"]["seed"] == 42
        and timing["width"] == cost["width"] == 16384
        and timing["warmup"] == 20
        and timing["measured"] == 100
        and cost["sampled_positions"] == N
        and cost["sample_step"] == 2
        and cost["measured_positions_per_second"] == timing["training_throughput"]
        and receipt["recipe"]["policy"] == [12, CHUNK, 65]
    )
    observed = cost["matrix_flops_per_position"] * N
    rate = observed / N * timing["training_throughput"] / WORLD / 1e12
    require(
        observed > 0
        and int(observed) == observed
        and math.isclose(cost["estimated_per_gpu_matrix_tflops"], rate, rel_tol=1e-12)
    )
    return int(observed)


def estimate(recipe, screen, targets, extra):
    measured = total(screen)
    projected = measured - body() - extra
    count, remainder = divmod(projected, POSITION_PROJECTION)
    require(not remainder and 3 * targets <= count <= 4 * targets)
    repeats = count - 3 * targets
    retained = targets - repeats
    require(retained > 0 and retained % BATCH_CHUNK == 0)
    per_worker = retained // WORLD
    old_bytes = per_worker * 4 * V
    # Stay within the exact previous score-payload budget, including the
    # two FP32 per-row summaries in the anchored variant.
    new_chunks = old_bytes // (CHUNK * (2 * V + 8))
    candidate = new_chunks * BATCH_CHUNK
    require(retained < candidate <= targets)
    change = (candidate - retained) * POSITION_PROJECTION
    p = screen["profiles"][0]
    # Dense gradient zero writes displaced by the scratch buffer. This
    # count excludes sparse index writes and every normalization read.
    cleared_before = 4 * V * targets
    cleared_after = 4 * V * (targets - candidate + new_chunks * WORLD * TILE)
    return dict(
        id=recipe["id"],
        matrix_per_position=measured / N,
        matrix_tflops_per_gpu=p["cost"]["estimated_per_gpu_matrix_tflops"],
        measured_positions_per_second=p["profile"]["training_throughput"],
        sampled_utilization_pct=p["telemetry"]["mean_util_pct"],
        sampled_board_fraction=p["telemetry"]["mean_memory_fraction"],
        ce_weighted_targets=count,
        ce_matrix_share=projected / measured,
        local_refinement_per_position=extra // N,
        conditional_on_matched_masks=dict(
            active_targets=targets,
            replayed_targets=repeats,
            retained_targets=retained,
            average_full_chunk_equivalents_per_gpu=per_worker // CHUNK,
            average_retained_score_bytes_per_gpu=old_bytes,
            candidate_retained_chunks_per_gpu=new_chunks,
            candidate_score_and_summary_bytes_per_gpu=new_chunks * CHUNK * (2 * V + 8),
            candidate_replayed_targets=targets - candidate,
            displaced_matrix_fraction=change / measured,
            displaced_matrix_per_position=change // N,
            displaced_dense_zero_bytes_per_gpu=(cleared_before - cleared_after) // WORLD,
        ),
    )


def infer(pointer, lexical, local, old):
    entry = old["pointer"]
    targets = entry["ce_targets"]
    repeats = entry["ce_replayed_targets"]
    # The old learned router computes separate page keys, block queries and
    # a detached dense coarse shortlist over complete/open 128-token regions.
    learned = N * 3 * 2 * D * (128 // 16 + 128 // 32) + N // 32 * 2 * 128 * (16384 // 128)
    require(
        total(pointer)
        == entry["matrix_flops"]
        == body() + learned + (3 * targets + repeats) * POSITION_PROJECTION
    )
    expected = dict(
        adjusted=True,
        copy_dim=64,
        correction="surviving",
        decoder="diffusion",
        hierarchy=True,
        memory="additive",
        retrieval="lexical",
        size="200m",
        supervision="none",
    )
    require(
        lexical["recipe"]["architecture"] == expected
        and local["recipe"]["architecture"]
        == dict(expected, refinement="deterministic", rounds=2)
    )
    result = [
        estimate(row["recipe"], row, targets, extra)
        for row, extra in ((lexical, 0), (local, refiner()))
    ]
    delta = total(local) - total(lexical) - refiner()
    require(delta % BATCH_CHUNK == 0 and delta % (BATCH_CHUNK * POSITION_PROJECTION) == 0)
    return dict(
        screen_sample_positions=N,
        projected_matrix_per_target=POSITION_PROJECTION,
        score_columns=V,
        chunk_rows=CHUNK,
        tile_rows=TILE,
        refinement_matrix_delta_per_position=refiner() // N,
        residual_projection_delta_per_position=delta // N,
        additional_replay_chunks_per_gpu_equivalent=delta // (BATCH_CHUNK * POSITION_PROJECTION),
        screens=result,
    )


def audit(screen_directory):
    payloads = [(Path(screen_directory) / name).read_bytes() for name in FILES]
    return {
        **infer(*(json.loads(x) for x in payloads)),
        "source_sha256": {
            k: hashlib.sha256(raw).hexdigest() for k, raw in zip(FILES, payloads, strict=True)
        },
    }
