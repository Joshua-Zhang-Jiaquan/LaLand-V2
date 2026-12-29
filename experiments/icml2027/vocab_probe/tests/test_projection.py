"""Tiny in-memory receipts independently lock the published arithmetic."""

import copy
import pytest
from vocab_probe import projection as p


def receipts():
    def profile(name, flops, **extra):
        recipe = dict(
            id=name,
            policy=[12, 1024, 65],
            seed=42,
            architecture=dict(
                adjusted=True,
                copy_dim=64,
                correction="surviving",
                decoder="diffusion",
                hierarchy=True,
                memory="additive",
                retrieval="lexical",
                size="200m",
                supervision="none",
                **extra,
            ),
        )
        rate = flops * 400000 / 8 / 1e12
        return dict(
            seed=42,
            world=8,
            recipe=recipe,
            profiles=[
                dict(
                    profile=dict(
                        width=16384, warmup=20, measured=100, training_throughput=400000
                    ),
                    cost=dict(
                        world=8,
                        width=16384,
                        sampled_positions=524288,
                        sample_step=2,
                        measured_positions_per_second=400000,
                        matrix_flops_per_position=flops,
                        estimated_per_gpu_matrix_tflops=rate,
                    ),
                    telemetry=dict(mean_util_pct=98.0, mean_memory_fraction=0.90),
                )
            ],
        )

    return (
        profile("pointer", 1179485198.4921875),
        profile("s17", 1179438094.4921875),
        profile("s21", 1188643694.4921875, refinement="deterministic", rounds=2),
        dict(
            pointer=dict(
                matrix_flops=618389935747072, ce_targets=246997, ce_replayed_targets=165077
            )
        ),
    )


def test_independent_counts():
    record = p.infer(*receipts())
    assert record["refinement_matrix_delta_per_position"] == 5226240
    assert record["residual_projection_delta_per_position"] == 3979360
    assert record["additional_replay_chunks_per_gpu_equivalent"] == 2
    for row, n, want, payload in zip(
        record["screens"], (10, 8), (906068, 922452), (19, 15), strict=True
    ):
        assert row["ce_weighted_targets"] == want
        assert 0.18 < row["ce_matrix_share"] < 0.19
        scenario = row["conditional_on_matched_masks"]
        assert scenario["candidate_retained_chunks_per_gpu"] == payload
        assert scenario["average_full_chunk_equivalents_per_gpu"] == n
        assert (
            scenario["candidate_score_and_summary_bytes_per_gpu"]
            < scenario["average_retained_score_bytes_per_gpu"]
        )
        assert (
            scenario["displaced_dense_zero_bytes_per_gpu"] == payload * (1024 - 128) * 4 * 248070
        )
        assert 0.01 < scenario["displaced_matrix_fraction"] < 0.02


@pytest.mark.parametrize(
    "change",
    [
        lambda p: p[2]["recipe"]["architecture"].update(rounds=8),
        lambda p: p[1]["profiles"][0]["cost"].update(estimated_per_gpu_matrix_tflops=999),
        lambda p: p[1]["profiles"][0]["cost"].update(matrix_flops_per_position=1),
        lambda p: p[0]["recipe"].update(policy=[12, 1536, 65]),
        lambda p: p[3]["pointer"].update(ce_targets=42),
        lambda p: p[1].update(seed=43),
    ],
)
def test_reject_inconsistent_aggregates(change):
    bundle = copy.deepcopy(receipts())
    change(bundle)
    with pytest.raises(ValueError):
        p.infer(*bundle)
