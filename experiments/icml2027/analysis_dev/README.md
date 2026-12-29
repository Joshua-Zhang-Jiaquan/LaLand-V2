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
