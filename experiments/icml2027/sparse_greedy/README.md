# Exact top token with vocabulary tiles and sparse corrections

**Status on 31 December 2026.** The candidate matched every greedy ID on the training-only check. Its scores failed the prespecified agreement test against the existing implementation. Independent FP64 measurement locates the larger numerical error in the original FP32 path. The reference implementation stays offline. These measurements do not qualify a device path or alter the trained model.

## Method and scope

The [implementation](./__init__.py) takes the existing vocabulary logits and aligned copy terms. The [proof](DESIGN.md) reduces greedy selection to the vocabulary maximum and the sparse support. Sort the support including the vocabulary winner, add all duplicate contributions in log space and evaluate only the last member of each ID group. Resolve ties using the smallest token ID. Compute the vocabulary normalizer in bounded panels with the same maximum for every tile. The vocabulary projection remains full width. For vocabulary size V, K sparse slots and tile size W this reference takes O(V + K log K) work and O(W + K) additional storage per token. This is a decoding operation. The training objective already scores the observed target directly.

## Same checkpoints, independently normalized scores

The [first check](audit.py) compared FP32 log probabilities with the current deployed combine operation. Each reader used the same three preselected training examples, 256 scored positions apiece, at update 8,834. We retained the BF16 model outputs and the original projection shape. Both tile sizes picked the same IDs as the original, including on 17 small-margin positions. Each readout has 32 aligned historical copy slots. The maximum permitted discrepancy was 0.00002 nats.

| Reader | Greedy matches | Gap at most 0.00004 | Maximum absolute difference from original |
|---|---:|---:|---:|
| [F1](evidence/f1-8834.json) | 768/768 | 11 | 0.00011861 |
| [F2](evidence/f2-8834.json) | 768/768 | 6 | 0.00012493 |

Both maximum differences exceed the tolerance. The [follow-up](DIAGNOSIS.md) kept both implementations unchanged, normalized the distributions in FP64 and added duplicate masses into a full vocabulary independently. The maximum normalization residual was 3.47 × 10⁻¹³ or less. All greedy IDs matched this independent reference as well.

| Reader | Original max error | Original count at or above 0.00002 | 8,192 tile max error | 4,096 tile max error |
|---|---:|---:|---:|---:|
| [F1](evidence/literal-f1.json) | 1.185 × 10⁻⁴ | 546 | 8.734 × 10⁻⁷ | 9.421 × 10⁻⁷ |
| [F2](evidence/literal-f2.json) | 1.248 × 10⁻⁴ | 548 | 8.028 × 10⁻⁷ | 9.866 × 10⁻⁷ |

Both tile sizes stayed below the tolerance against the FP64 calculation on all 1,536 positions. For F2, the maximum error at the winning token in the original vocabulary normalization alone was 0.00012486. This is consistent with [the prior normalization audit](../copy_numerics/README.md). The result concerns CPU log probabilities on these examples. It cannot explain the remaining gap to Qwen or establish any H100 numerical problem.

## Extra tensor outputs for 64 projected tokens

Both readouts start with the same 64 × 248,070 logit matrix. Each row of the table includes the aligned head operation. The original then forms all scores for greedy selection. The candidate uses an 8,192-entry vocabulary tile and returns the top token and score.

| FP32 route | Full output matrices after projection | Largest new tensor in elements | Cumulative new output storage in bytes | ATen calls |
|---|---:|---:|---:|---:|
| Original | 3 | 15,876,480 | 192,668,172 | 86 |
| Tiled | 0 | 524,288 | 65,365,391 | 354 |

Dispatch tracing counts fresh tensor outputs, excluding aliases of operator inputs. Cumulative bytes can include reused storage at different times. They exclude kernel scratch space. More calls could offset the memory benefit. There is no peak allocation, latency or throughput claim. The primary gate still failed and any application requires independent qualification.

### Simultaneously retained outputs

The [lifetime audit](retained.py) tracks new tensor storage through weak references, preserving live aliases. It samples storage at ATen operator boundaries and first reproduces the counts above. Across 12 projection tiles on each of [F1](evidence/retained-f1.json) and [F2](evidence/retained-f2.json), the original implementation retained up to **47,722,112 elements** at once, or 190,681,600 bytes. The candidate retained up to **1,063,680 elements**, or 4,257,024 bytes. Both exclude the input logits, model parameters, any allocations invisible to ATen and allocator overhead. These are CPU tensor observations. They do not measure process memory or H100 memory.

An initial verifier compared one tile width with an earlier maximum over two widths. It failed on F1. The corrected verifier replays both widths to check that maximum and traces only the specified 8,192 tile for the storage comparison. Both models then reproduced the preceding log probability differences exactly.

## Reproduction

Use the pinned training workspace and original checkpoint sidecars. [The historical reader](../historical_reader/README.md) runs the authenticated model code. From `experiments/icml2027`, use one CPU thread and set the private path variables in the local process.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for arm in F1 F2
do
    python -B -m historical_reader sparse_greedy.audit --root "$ROOT" --pilot "$PILOT" --arm "$arm" |
        cmp - "sparse_greedy/evidence/${arm,,}-8834.json"
    python -B -m historical_reader sparse_greedy.diagnose --root "$ROOT" --pilot "$PILOT" --arm "$arm" |
        cmp - "sparse_greedy/evidence/literal-${arm,,}.json"
    python -B -m historical_reader sparse_greedy.retained --root "$ROOT" --pilot "$PILOT" --arm "$arm" |
        cmp - "sparse_greedy/evidence/retained-${arm,,}.json"
done
```

Each measurement reproduced byte for byte on a second invocation. Tests include padding, duplicate IDs, all-vocabulary and all-copy limits, equal maxima, extreme offsets, invalid inputs and large vocabulary panels. The real-model rows are repeated measurements of three inputs, so the count of predictions does not represent 1,536 independent samples.
