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
