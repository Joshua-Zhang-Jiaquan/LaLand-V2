# Frozen development analyses

## Layer weights and memory interventions

Run the following on CPU against an original pilot checkpoint. Each intact example is the first binding of the corresponding phase A document. The output directory must be new.

```bash
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m analysis_dev.attention \
    --checkpoint "$CHECKPOINT" --data "$PILOT" --out "$PRIVATE_OUT"
```

Only `attribution.json` is a public aggregate. Mean masked NLL covers the first four prediction positions in a fully masked block. All contrasts use the same 40 documents with a paired, language-stratified bootstrap. CPU BF16 may differ from GPU BF16.

The oracle and wrong controls differ in the second historical slot. The first contains the recent page and the third contains their common companion. For each decoder layer we reconstruct the FP32 softmax partition over 48 historical slots, 32 local slots and one linear aggregate. The mean reconstructed linear mass over all 32 queries must agree with the layer's own output. Reported weights average only the first four queries. The nominal key, answer and trailing spans occupy the same eight, four and four offsets in either forced page. Weights describe attention allocation. They cannot by themselves show correct use of information.

The L-off control keeps H's prefix-conditioned plan but zeros every L history read, including its masks and background counts. All-off also resets the plan to the initial seed with a zero read. It preserves the original position and learned model parameters. This last condition is a distribution shift and serves only as a diagnostic. No forced answer enters the decoder inputs.

## Matched evidence and causal replays

The following checks run on the submission host after the corresponding jobs close and are reconciled. Keep the working directory private. The paired comparison verifies every recorded prompt, seed, target and exact-match flag against the pinned development protocol. It estimates whether the live retrieved pages even contain all target IDs. The scoring command verifies the entire receipt chain and reconstructs aggregates from differently sharded private rows on CPU.

```bash
python -m analysis_dev.paired --private "$PRIVATE" --pilot "$PILOT" --out "$REPORTS/paired-pilot.json"
python -m analysis_dev.scoring --private "$PRIVATE" --name score-pilot --out "$REPORTS/score-pilot.json"
```

For the endpoint B comparison, add `--endpoint` only after the endpoint job succeeds. The causal score compares 4K and 16K on the exact same suffix. Its diffusion schedule exposes the preceding clean slots at each successive prediction. Subtracting short minus long NLL makes a positive value favorable to full context.

## Synthetic binding check

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m analysis_dev.synthetic --out "$REPORTS/tiny"
```

This check is separate from the Nex screens. It uses eight streams of 512 positions per update, random nonrepeating keys, 16 equiprobable values and 128 new synthetic examples. Each query block begins with the value repeated four times. Keys are eight repetitions of one ID. Four queries occur per training stream and the last is scored at evaluation. Exposure is deliberately easy and includes no natural-language text. The evidence pages only enter the router loss. Forced reads are diagnostic. The resulting scores do not contribute to model ranking.

For the separate head-on and head-off mechanism check, run the following command.

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m analysis_dev.copy_probe --out "$REPORTS/copy"
```

After 400 updates, disable the copy path at the same checkpoint. Also rotate each non-query source page by one to four tokens, using a fixed generator independent of training. This moves the key and value together within the page. The input query and the gold response are unchanged. The test is deliberately out of distribution.

## Pilot boundary and linked-answer contrasts

Run on verified closed development attempts with the original pilot tree mounted read-only. The boundary script checks the hold marker, reference checkpoint, document pairing, exact position count and final telemetry coverage. Use a new report path on each replay. The other prerequisite for the causal command is the earlier score-pilot attempt.

```bash
python -m analysis_dev.endpoint --private "$PRIVATE" --pilot "$PILOT" --out "$REPORTS/endpoint-8834.json"
python -m analysis_dev.endpoint --private "$PRIVATE" --pilot "$PILOT" --out "$REPORTS/score-pilot-16k.json" --causal
python -m analysis_dev.paired --private "$PRIVATE" --pilot "$PILOT" --out "$REPORTS/paired-endpoint.json" --endpoint
python -m analysis_dev.scoring --private "$PRIVATE" --name score-objectives --linked-baseline --out "$REPORTS/score-objectives.json"
```

Use the attention command above on the pinned B step 8,834 checkpoint. Only publish aggregate outputs. The linked bootstrap draws documents within language and task and recomputes the token, page and query denominators for each draw. A degenerate interval when all answers failed says only that the observed sample had no between-condition differences.

## Paired 16K component screens

Preserve each verified 512-step report before any continuation. Supply the independent reports from the [operations reader](../ops/report.py) in a directory containing only the named screen exports. A common origin, exact recipe, seed, positions, training release and development documents are required. Producing a paired report does not select an anchor.

```sh
python -m ops.report --private "$PRIVATE" --pilot "$PILOT" --run "$ID" --out "$REPORTS/$ID.json"
python -m analysis_dev.screens --private "$PRIVATE" --reports "$REPORTS" --out "$REPORTS/paired.json"
python -m analysis_dev.screen_table --root "$REPORTS" > "$REPORTS/README.md"
```

For the public table, run `python -B scripts/icml2027-screens.py` from the repository root with the same Python path. It adds the reader comparison link outside the pinned Phase D dependencies. Use `--check` to compare the generated bytes to the published table.

Include `--anchor "$DECISION"` in the second command for slots 21–33. That file must equal the result of repeating the [routing decision](../campaign/anchor.py) on the three original reports. Use a new output file for a fresh replay. The [independent profile audit](../profile_audit/README.md) reconstructs logical matrix work for slots 07 and 08.

| Slots | How to interpret the difference |
|---|---|
| 08 − 07 | Add a pointer read. Parameter count changes by 54,945. |
| 09–11 versus 08 | Cross diagonal forget and write on the same exhaustive route. |
| 12 − 08, 13 − 11 | Remove length correction with and without decay. |
| 14, 15 and 17 versus 08 | Change routing. Slots 15 and 17 have no supervised router loss. |
| 16 − 07 | Remove exact historical pages from the non-pointer model. |
| 18–20 versus 08 | Vary exclusion and background on the exhaustive route. |
| 21–24 | Compare tied state updates, local versus persistent state and the optional latent target. |
| Anchor, 21, 25–30 | Cross H/L hierarchy, token decoder and state refinement. |
| 31–33 versus 21 | Change update count or untie state layers. |
| Anchor or 21 versus 34–38 | Compare to five standalone controls at the same number of positions. |

For each completed pair we resample the text suffixes, single-key probes and linked documents separately. Language effects use 64 documents per domain, seed 77. Single-key effects use 20 documents per language, seed 42. Linked effects use four documents per language and task, seed 42. Never pool these panels. Every interval uses 10,000 resamples. Hardware telemetry and actual costs remain separate. No raw documents, individual predictions, private file names or model weights are in the table.

### Replay the registered route interventions

For the original three development checkpoints, keep the selection file fixed before reading the post hoc results. Run once per closed attempt using `score-routes` or `score-content`. The independent readback checks aggregate commitments against the worker output, reconstructs scores from private shards and confirms the endpoint identities against all three verified 512-step reports.

```sh
python -m analysis_dev.route_audit --name "$ID" --private "$PRIVATE" --pilot "$PILOT" \
    --reports "$REPORTS" --decision "$DECISION" --out "$FRESH_REPORT"
```

Retain the [route observer](../evaluation/ROUTE_AUDIT.md) and [frozen reader](../content_reader/DEVELOPMENT.md) at their published source digests. Never publish the private shards.

### Conditional routing and teacher preflight

Use the reviewed screen checkout on the import path and the original development manifests. Keep private output, including case scores and rank commitments, outside the repository. Each scoring command creates a fresh output. The protected pair search checks page coverage without running a language model. The CPU runner is an independent BF16 check of generated answers with the CPU random number generator. Compare its two routes within the run. Keep the H100 comparison separate.

```sh
python -m campaign.preflight --private "$PRIVATE" --out "$FRESH_PREFLIGHT"
python -m analysis_dev.protected --private "$PRIVATE" --pilot "$PILOT" \
    --reports "$REPORTS" --out "$FRESH_COVERAGE"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
python -m analysis_dev.conditional_cpu \
    --checkpoint "$PRIVATE/results/s17-lexical-s42/step-000512.pt" \
    --data "$PILOT" --out "$CPU_DIR"
python -m analysis_dev.conditional_cpu --verify "$LOGGED_COMPLETE_SHA256" \
    --data "$PILOT" --out "$CPU_DIR"
```

Retain the complete digest from the first process for the second check. Only the verified aggregate is eligible for publication. For the eight-rank replay use [the GPU reader](../conditional_reader/README.md). The [context checks](../context_dev/README.md) and the [operator qualification](../long_probe/README.md) have separate commands and input contracts.

### Interim comparison at 67,108,864 positions

The interim checker reads step 128 only, even when a worker has progressed further. It hashes each model payload, replays the registered screen identity, reconstructs the development aggregates, checks the initial checkpoint replay and takes the timing window from updates 21–120 on eight cards. Only ordered comparisons in the screen schedule are accepted. The original development path is preserved, including its initialization and RNG conventions. These exploratory results have no role in selecting the winner.

```sh
python -m analysis_dev.interim --private "$PRIVATE" --out "$FRESH_INTERIM" 21 17
```

The [first comparison](../../../results/icml2027/screens/early-21-17.json) fixes the lexical route. Positive change in context benefit means a larger short-minus-long difference relative to the other system. Both systems can still incur a penalty from the longer input. The interval resamples development documents and conditions on the observed weights.

### Completed screen trajectories

Run the following after independently verifying both endpoint reports. The first slot is the candidate. Use the registered order for the comparison.

```sh
python -m analysis_dev.trajectory --private "$PRIVATE" --reports "$REPORTS" \
    --out "$FRESH_TRAJECTORY" 21 17
```

The primary trajectories align 128, 256, 384 and 512 updates. The intermediate text-only evaluations lack linked answer counts. The separate first-clock panel uses the first update reaching one trainer H100-hour before scoring and saving. Its recorded time includes that evaluation through the trainer clock reading. The two steps and actual H100-hours can differ. The panel verifies both pinned checkpoint payloads. It excludes teacher preparation and cannot serve as the finalist clock. Do not rank models on it.
