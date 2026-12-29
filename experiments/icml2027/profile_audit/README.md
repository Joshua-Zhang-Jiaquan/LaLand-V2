# Independent 16K screen audit

This CPU checker reconstructs the matrix arithmetic of the paired 200M evidence and evidence-plus-pointer screens from four aggregate receipts per run. It uses only the Python standard library. It does not import a trainer, read checkpoints or load examples.

## Run

From the repository root, set `EVIDENCE` and `POINTER` to the two directories containing these files.

| Receipt | Purpose |
|---|---|
| `execution-16384.json` | Step 2 operator, worker and sample counts |
| `replay-16384.json` | SHA-256 of the execution file and differences from the clean repeat |
| `profile.json` | 20 warm-up updates and 100 measured updates at 16,384 positions per row |
| `cost-profile-16384.json` | Previously reported throughput and arithmetic rates |

```bash
export PYTHONPATH="$PWD/experiments/icml2027"
python -S -m profile_audit --evidence "$EVIDENCE" --pointer "$POINTER"
python -S -m unittest discover -s experiments/icml2027/profile_audit/tests -v
```

The tests generate both fixtures from synthetic counts with exactly half the positions scored. They run without either directory. The command prints aggregate values only and returns a nonzero status upon failure. For the specific validation error, use `audit_pair(evidence_dir, pointer_dir)` or `audit_screen(directory, pointer=True)` in Python.

## Reconstruction

The check is specific to eight workers with four rows each, 32-token blocks, two selected 16-token pages, evidence supervision and the four-level masked decoder. One step covers 524,288 positions. The model has width 640, a 256-wide tied embedding, 20 encoder layers and eight decoder layers. The first 12 encoder layers are retained. The optional pointer uses width 64.

The arithmetic counts two operations per multiply-accumulate. In [geometry.py](geometry.py), a layer with FFN width `f` takes `2 × 640 × (2 × 640 + 2 × 128 + 3 × f)` BF16 matrix operations per position. Each scored vocabulary target adds `2 × 256 × (640 + 248070)` in the forward pass. Logical FP32 work includes the feature-state contractions, exact 32- or 80-key reads and detached coarse router. The backward pass excludes the detached shortlist. Checkpoint replay stops before the final FFN projection after its inputs have been saved.

The two runs must match on the number of vocabulary targets and replayed targets. A second check reconstructs the log-softmax shapes, including 34 evidence candidates per block and the optional pointer. The pointer adds a query projection, a source projection, a scalar gate and 32-key scores. Its predicted matrix increment is `3 × (2 × (640 + 128) × 64 + 2 × 640 + 2 × 32 × 64) = 311040` per position including backward.

The checker sums the operator counts and reconciles every phase, rank, parameter size and optimizer footprint. It requires exact agreement for sampled replay values and the six reported loss or gradient differences. This strict criterion applies to these two receipts. It does not establish equality of every parameter. The sampled memory diagnostic inspects positive mass coordinates at the opening step. Its report cannot certify long-context numerical stability.

## Interpretation

* The arithmetic rate is the sampled step's logical matrix work per position multiplied by the training throughput over updates 21 through 120, divided by eight. The estimate includes checkpoint recomputation. The report also separates BF16 and FP32 rates and gives a rate excluding the identified replay. These estimates cannot establish hardware instruction throughput, model FLOP utilization or the execution cost of every step. Mask counts and retention can vary.
* `ce_projection_share` includes vocabulary projection replay. It overlaps `replay_share`. Neither fraction measures kernel time. Scalar work, communication collectives and unmodeled floating-point outputs are outside the matrix total.
* NVIDIA defines [GPU utilization](https://docs.nvidia.com/deploy/nvidia-smi/index.html#utilization) by kernel activity during sampling intervals. High busy time can coexist with idle compute capacity. [SM occupancy](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html) describes active warps relative to the hardware limit. These aggregates cannot resolve SM occupancy, tensor core utilization, HBM bandwidth or communication stalls.
* `mean_end_board_fraction` averages device usage sampled after each update. `estimated_peak_board_gib` adds peak allocator reservations and a snapshot of other device usage. The allocation peak comes from the instrumented second step. A precise time series of board usage is unavailable.
* The replay digest binds only the execution receipt. Timed rates are checked for internal consistency. This checker cannot authenticate the run source, seed, row identities, checkpoint lineage or raw timing history from four summaries. Keep the provenance and training audit separate.
