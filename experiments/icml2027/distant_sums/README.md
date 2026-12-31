# Does the reader use two distant operands?

The development binding probes can be solved by finding a repeated phrase and copying its continuation. This diagnostic uses the existing three-digit addition format. Every query is identical across four versions of a document. Changing one distant digit of x or y changes the first required answer digit. The last 4,096 positions stay identical. Neither evidence page nor the final query page contains any of the four possible first answer digits. The lexical key consists of eight unused ordinary IDs. This deliberately makes retrieval easy.

## Frozen design

Use the first 20 English and first 20 Chinese backgrounds of the existing development panel. Within each language the two source orders and the carry conditions each occur ten times. At every width both records are in the first half of the stream, with the gap measured from the end of the record page to the beginning of the query page. At 524,288 positions that gap is strictly greater than 262,144 for *both* operands. The longer panels use the existing constructed long-development stream. A future long-panel run is conditional on entry to its training stage. No confirmation case or standalone 524K evaluation is needed.

The initial 16K inventory digest is `c013e5bc8c0284fa835e272689c260f384889f7e5e8e5e5f90248f12f6ceb783`. The trial unit is a background and its four counterfactual prompts. Preserve all four rows and both source orders, even when retrieval fails. The first F2 step-128 family was used to check wiring before aggregate measurement. This is development evidence on reused sources.

- Report unprompted three-token greedy exact and first-token accuracy out of 160, and all four answers correct out of 40 families. Report both relevant pages selected, plus the presence of the correct or an alternative leading digit on a selected page. Distinguish a routing failure from failure with access to both pages.
- Separately restrict the first-token scores to the four possible leading digits **after** decoding. A fixed prediction receives one of four credits per family. A reader blind to one operand can score at most two. Split credit equally for tied maxima. The four-way column is diagnostic and cannot substitute for generation.
- For each operand, hold the other fixed and average the log odds favoring the correct leading digit over its swapped alternative, in both directions. A predictor invariant to that operand has exactly zero mean margin. Both margins and successful generation matter. Changes to digit probabilities alone do not demonstrate correct arithmetic.
- Compare live predictions with feedback, copying, linear memory, sparse memory or both memory paths disabled at prediction time. In the cycle-three feedback control the second query is held fixed. In cycle four the feedback correction is bypassed entirely. The sparse-off control also disables copying and returns the exact pages to linear history. The memory-off control leaves the encoded prefix in place.
- Compare F2 with F1 and H2 with H1 at identical updates and source release. Positive gains favor the live two-read model. Intervals use 10,000 resamples of families, stratified by language, conditional on seed 42. An interval of [0, 0] when all pairs fail reflects a lack of observed differences. This analysis cannot authorize promotion or characterize training-seed uncertainty. The main development gates and training-hour requirements still apply.

## Offline execution

Use one CPU thread, the training imports, a private directory per checkpoint and panel, and the existing development root `PILOT`. Obtain `PAYLOAD` separately from the training receipt. The CPU BF16 reader checks the checkpoint digest, recipe, model keys and exact scheduled position count. A checkpoint must have finished at least one update at the requested width or longer. Use the same `--span` throughout and independently retain the panel digest as `PIN`.

```bash
python -B -m distant_sums pin --pilot "$PILOT"
python -B -m distant_sums run --pilot "$PILOT" --panel "$PIN" \
  --checkpoint "$CHECKPOINT" --expected "$PAYLOAD" --private "$PRIVATE"
python -B -m distant_sums replay --pilot "$PILOT" --panel "$PIN" \
  --private "$PRIVATE" --expected "$PAYLOAD" --receipt "$RAW" \
  --base "$PAIR_CONTROL" --base-expected "$BASE_PAYLOAD" --base-receipt "$BASE_RAW"
```

Every saved family binds the prompt, outputs, checkpoint, model and diagnostic code hashes, and Torch version. Store the cumulative receipt from standard error separately after each family. To resume, repeat `run` with `--receipt` set to the trusted receipt of the completed prefix. With no saved family, omit it. A changed implementation needs a fresh run in an empty directory. For a single replay, omit all three base arguments. Replay regrades recorded outputs without loading weights. Keep the raw files private and review only the aggregate JSON.

## Read-only regrade for 241872d

The original format omits implementation hashes. Only use this exception for complete directories independently known to come from commit `241872d37bad88c213c6c41265ffe912ed6ddb23e6a1eb644b79e5257f529eeb`, cycle four step 128 and the original 16K panel. Under trusted custody, record each directory's ordered digest separately as `RAW` or `BASE_RAW`. Check the pipeline's exit status. It covers the header and all 40 family files, excluding summaries.

```bash
set -o pipefail
(cd "$PRIVATE" && sha256sum bind.json english-{00..19}.json chinese-{00..19}.json) | sha256sum
python -B -m distant_sums regrade-241872d --pilot "$PILOT" --panel "$PIN" \
  --private "$PRIVATE" --expected "$PAYLOAD" --receipt "$RAW"
```

Use the same three base arguments as for replay to compare a pair. The old files remain untouched. A new digest cannot establish historical provenance. If custody is uncertain, measure again using the new format.
