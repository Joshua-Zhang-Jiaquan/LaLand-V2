# LaLand-V2 Nex-N3 pilot summary

Historical snapshot from December 25, 2026 at 12:37 UTC. See the [December 26 review and next milestone](hl-nex-milestone/README.md) for the completed controls, checkpoint sweep and training stops.

The project aims to combine two models under 4B parameters each and reach or exceed Qwen3.5-35B quality with low compute cost. This pilot tests a 542.65M-parameter H/L design, with 297.91M in L and 244.74M in H and its interface. The pilot measures language-modeling loss on Nex-N3 development data. A Qwen comparison and zero-shot QA results are still pending.

## Training and controls

| Run | GPUs | Progress | Latest result |
|---|---:|---|---|
| Main H/L BF16 pilot | 8 H100 | 1,864 / 3,815 updates, 48.9%, 977.27M positions | Step 1,750 checkpoint verified, development CE 3.770903 |
| Equal-token L-only control | 8 H100 | 165 / 296 matched updates, through step 1,119 | Step 1,000 development CE 4.314527 |
| Step-1,250 zero-gate evaluation | H100 BF16 and CPU FP32 | Both complete, 32 development windows per evaluation | Both macro CE differences smaller than 0.00002 |
| Native FP8 training trial | 8 H100 requested by the local dispatcher once capacity frees | Prepared, awaiting capacity | 14 CPU tests passed. Native GPU results pending |

Recent main-run throughput was approximately 36,801 positions/s with a 50-update training CE of 3.8055. Over the last five minutes of sampled telemetry, utilization averaged 94.3% and actual memory usage averaged 69.96 GiB per GPU. Peak estimated board memory during continuation was 72.83 GiB. Step 2,000 is the next scheduled save. [Progress and per-update metrics](hl-nex-progress/README.md)

## Development loss and data

| Checkpoint | English | Chinese | Math | QA | Macro CE |
|---|---:|---:|---:|---:|---:|
| L-only foundation, 954 | 4.982557 | 5.866094 | 3.777297 | 2.841354 | 4.366825 |
| H/L, 1,250 | 4.715024 | 5.459468 | 3.513300 | 2.585099 | 4.068223 |
| H/L, 1,500 | 4.564502 | 5.233174 | 3.378185 | 2.474428 | 3.912572 |
| H/L, 1,750 | 4.429114 | 5.039615 | 3.251632 | 2.363250 | 3.770903 |

The pilot targets 2,000,158,720 positions. The planned pilot shares are 27.60% English, 22.61% Chinese, 27.58% math and 22.21% QA. These are shares of the pilot schedule. The pilot uses Qwen3.5 token IDs and 4,096-position windows. Development CE weights the four domains equally. QA CE measures prediction loss on QA text. [Data mixture and training notes](hl-nex-pilot/README.md)

The 6.84% drop from the L-only foundation to H/L step 1,250 spans 155.19M extra positions. At the early matched step 1,000, L-only CE was 4.314527 and H/L CE was 4.314753, a difference of 0.000226 favoring L-only in this snapshot. The principal matched comparison is at step 1,250. Both arms start from step 954, and the logged continuation matched the original H/L data counts, active targets and L learning rates in the checks performed. The original H/L interval was 22.7% slower in positions/s than the L-only foundation interval. Comparing runtime over matched updates will give a cleaner cost estimate. [L-only control and evaluation protocol](hl-nex-controls/README.md)

## H feedback and recovery

| Step-1,250 evaluation | Full H/L CE | Zero-gate CE | Zero-gate minus full | Paired 95% interval |
|---|---:|---:|---:|---:|
| H100 BF16 | 4.0682227 | 4.0682274 | +0.0000047 | [−0.0000595, +0.0000684] |
| CPU FP32 | 4.0682006 | 4.0681815 | −0.0000192 | [−0.0000285, −0.0000122] |

The BF16 interval spans zero. FP32 slightly favors disabling H feedback, by about two hundred-thousandths of a CE point. Both evaluations paired the same checkpoint, 165 documents and 130,876 active targets. The gate test measures the immediate effect of feedback. The matched training control measures the contribution of H during learning. [Paired results and uncertainty](hl-nex-controls/README.md)

The logged gate magnitude peaked at 0.02342 at step 1,091, then measured 0.003578 at 1,250, 0.00001854 at 1,500 and 0.00007752 at 1,750. Median raw H gradient declined 91.29% across the first and last 50 retained updates of the original H/L segment. Dividing by the feedback multiplier changes the trend and is sensitive near zero. Neither gradient diagnostic establishes a quality gain. [Reproducible gradient analysis](hl-nex-pilot/RESPONSE.md)

The original run hit an OOM at step 1,262. The continuation restored step 1,250, replayed 11 unsaved updates and passed the failure point. Step 1,750 has both weight files and all eight optimizer shards verified. The running pilot uses a 73 GiB estimated board-memory threshold for qualification and a separate 71.25 GiB PyTorch allocator cap. [Recovery audit and exact trainer](hl-nex-pilot/REVIEW.md)

## FP8 experiment

The trial compares 24 BF16 and 24 FP8 optimizer updates from the same step-1,250 checkpoint, weights, optimizer state, data cursor and learning-rate schedule. It uses native E4M3 forward and E5M2 upstream-gradient arithmetic for selected dense projections, BF16 matrix outputs and FP32 recurrent scans and optimizer state. Both arms use the same BF16 development evaluation. Offline checks verified the checkpoint payloads and the 24 replay batches. The local dispatcher is waiting for the L-only allocation to release eight cards within the 16-GPU cap. The intended outputs are paired throughput, memory peaks and development CE. [Implementation and checks](../experiments/hl-nex-pilot/fp8/README.md)

The scaling decision remains open until the matched control establishes H's value and the native FP8 run measures its speed and loss trade-off.
