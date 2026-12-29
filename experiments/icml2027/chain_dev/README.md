# Can a support choice survive neural generation?

The [registered post hoc comparison](../chain_transfer/README.md#next-development-comparison) uses S17 at 268,435,456 positions. Its learned neural read stays fixed. A separate raw-ID route lets the [frozen selector](../chain_transfer/README.md) discard the second ID page before computing the alignment. The new path incurs an additional CPU index, routing and address cost. The neural bank remains unchanged, so its lexical pair can differ from the extra ID pair. This analysis does not demonstrate adopting a new reader within a single budgeted lookup.

## Development addresses

The [address receipt](evidence/address.json) uses the same independently generated 32 linked documents and 40 single-key trials as the reader comparisons. Each number credits all answer IDs at the correct slots. A task name, answer width or support annotation never enters the prediction function. The selected arm uses a frozen 17-parameter gate fitted on one training packet. The companion variant instead uses the frozen [synthetic interference repair](../pair_pointer/README.md).

| Condition | Trials | First page | Both pages | Selected | Companion | Companion without rank |
|---|---:|---:|---:|---:|---:|---:|
| Direct span | 128 | 124 | 1 | 124 | 115 | 100 |
| Related records | 128 | 0 | 119 | 119 | 119 | 119 |
| Updated value | 128 | 99 | 117 | 120 | 113 | 113 |
| Arithmetic | 128 | 0 | 0 | 0 | 0 | 0 |
| All linked | 512 | 223 | 237 | 363 | 347 | 332 |
| First query only | 32 | 15 | 15 | 23 | 21 | 21 |
| Original single key | 40 | 40 | 25 | 40 | 40 | 39 |
| Original evidence removed | 40 | 0 | 0 | 0 | 0 | 0 |
| Updated single key | 40 | 30 | 40 | 40 | 40 | 40 |
| Unrelated key | 40 | 40 | 26 | 40 | 40 | 36 |
| Shifted source | 40 | 40 | 39 | 40 | 40 | 39 |
| Earlier query | 40 | 40 | 25 | 40 | 40 | 39 |

The selector used two pages on 125/128 related queries and 2/128 spans. The separate [synthetic calibration results](../selective_copy/README.md) show why the choice alone cannot decide whether to copy. Expanded synthetic fitting reduced false transfers on missing links from 768 to six, while direct recovery fell from 768 to 85. Identical local evidence can still require different answers. Address accuracy is an intermediate measurement. Standalone arithmetic recovery remains zero in all arms.

## Frozen scoring rule

For every committed block, let Aᵢ be the address weight at source slot i and M the total valid weight. The distribution at a destination slot is 0.5 times the sum of Aᵢ over matching IDs plus (1 − 0.5 M) times the native distribution. The ID distribution can abstain. An uninformed slot has zero mass and keeps the native distribution exactly. The latest committed page and the two historical pages are read before consulting the current answer. The 28 destination filters with no learned contrast abstain.

* [Generation](generate.py) uses the frozen greedy reveal schedule with identical seeds, K/V banks and prefix plans. The mixed and native branches generate their answers before teacher-forced scoring. The [review](report.py) pairs documents within language and task, checks compatibility with the address receipt and rejects a per-token causal NLL increase exceeding log(2) up to numerical tolerance.
* [Language](language.py) scores the same clean suffix at 4K and 16K. It reconstructs native causal NLL on the four affected slots and sums changes over all 256 tokens. The remaining 28 slots per block have exactly zero change with a fixed prefix. Earlier tokens within a block are observed, and later blocks can see only preceding clean blocks. Positions with no address mass on the target incur exactly −log(1 − 0.5 M) nats. The signed effect on supported tokens is reported separately. The two lengths use the same 10,000 document resamples. Positive changes indicate degradation.

Both checks use the CPU BF16 checkpoint paired with itself and FP32 address operations. Do not combine CPU measurements with the [H100 pointer-replacement experiment](../../../results/icml2027/screens/CONTENT.md). These are different interventions. This development work is outside the 38-screen roster and does not change the selection or confirmation protocol.

## Reproduce

Use the root of the original development data as DATA, S17's step-512 payload and sidecar as CHECKPOINT, and the private selector file reconstructed by [the fit](../chain_transfer/README.md#reproduction). The commands create separate private results. Keep raw case records and generated predictions private. Use each measurement's independent final receipt when reviewing it.

```bash
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q experiments/icml2027/chain_dev
python -m chain_dev.address --data "$DATA" --selector "$SELECTOR"
python -m chain_dev.language --data "$DATA" --selector "$SELECTOR" \
    --checkpoint "$CHECKPOINT" --out "$PRIVATE/language"
python -m chain_dev.language --data "$DATA" --out "$PRIVATE/language" --verify "$TEXT_RECEIPT"
python -m chain_dev.generate --data "$DATA" --selector "$SELECTOR" \
    --checkpoint "$CHECKPOINT" --out "$PRIVATE/generation"
python -m chain_dev.report --data "$DATA" --run "$PRIVATE/generation" --receipt "$GEN_RECEIPT"
```
