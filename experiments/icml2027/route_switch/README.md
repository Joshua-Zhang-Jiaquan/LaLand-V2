# Choose the neural pages and the extra copy branch together

[Fixed comparison](DESIGN.md) · [Execution check](EXECUTION.md) · [Ordinary language cost](../../../results/icml2027/screens/SHARED.md#ordinary-text) · [Lookup decision](../signature_dev/README.md)

**Question.** Can the S17 reader avoid the ordinary-text loss from changing its neural page pair whenever the frozen lookup declines a copy? This is a development intervention on a single trained checkpoint at step 512. Its implementation, thresholds and evidence stay separate from screen selection.

| Cell | Lookup accepts | Lookup declines |
|---|---|---|
| Lexical neural | Lexical neural | Lexical neural |
| Always | Protected + IDs | Protected + IDs |
| Lookup | Protected + IDs | Protected neural |
| Joint | Protected + IDs | Lexical neural |

[The stream](runtime.py) obtains the lexical and protected pairs from the same prefix index. It computes the existing signature before preparing the neural K/V bank. A declined query still incurs an ID gather on two historical pages and accesses the visible preceding page for the decision. One index query includes direct and bridge work. A single bank does not imply the same cost as lexical routing. The copy module adds mass only in slots zero through three. The neural page change can affect all 32 slots.

[The worker](worker.py) verifies the original paired and lookup records, repeats the lookup analysis, and checks the underlying inputs and generation decisions. All aligned linked and repeated key observations are included. [The paired calculation](generation.py) chooses whole outcomes and verifies the primary linked interval again from document differences. [The text calculation](text.py) reuses complete losses only for unanimous decisions. [Mixed decisions](causal.py) require chronological block scores from a fresh, aligned two-row replay, including the 28 other slots per block. A separate one-row execution check records any drift. The public [reconciler](reconcile.py) checks both parents against the reported estimates and decisions.

[Direct generation](live.py) is a separate check using the same clean prefixes. It measures discrepancies and reads, without reranking or adjusting the gate. The historical scores contain correct and incorrect outcomes, but do not retain raw answer strings. Agreement cannot establish that all wrong answers were identical. No autoregressive rollout across queries, optimization, independent test or latency measurement is performed.

## Reproduce

Run from the repository root using the recorded software environment. The local CPU tests need only synthetic inputs and the public records. The two identities must reproduce before using private inputs.

```sh
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
python -m pytest --import-mode=importlib -p no:cacheprovider -q experiments/icml2027/route_switch/tests
python -m route_switch.worker identity generation
python -m route_switch.worker identity text
```

| Family | Source digest |
|---|---|
| Generation | `7fdd3a4807e3d09e19136eb823e65846e52f72bb953cac40367d50e9cee9f9fe` |
| Text | `70abc403579f5323fc32f54d41dd6e1a4e06ad2510b82c31ee11e3bb9476945e` |

Only the measurement owner should run the following Bash commands with absolute paths to the authorized development material. Set `GEN_NATIVE` and `GEN_PROTECTED` to the two sealed generation packets, and the corresponding `TEXT_` variables to the two sealed text packets. Supply the same training-only selector and independently fitted gate files as in the original lookup experiment. Use a fresh private directory readable only by its owner.

```bash
gen=7fdd3a4807e3d09e19136eb823e65846e52f72bb953cac40367d50e9cee9f9fe
txt=70abc403579f5323fc32f54d41dd6e1a4e06ad2510b82c31ee11e3bb9476945e
common=(--data "$DATA" --selector "$SELECTOR" --gate-a "$FIT_A" --gate-b "$FIT_B")
g=("${common[@]}" --native "$GEN_NATIVE" --protected "$GEN_PROTECTED" --expected "$gen")
t=("${common[@]}" --native "$TEXT_NATIVE" --protected "$TEXT_PROTECTED" --expected "$txt")
for pass in a b; do
    python -m route_switch.worker analyze generation "${g[@]}" \
        --aggregate "$PRIVATE/answers-$pass.json" || exit 1
    python -m route_switch.worker analyze text "${t[@]}" --checkpoint "$CHECKPOINT" \
        --aggregate "$PRIVATE/text-$pass.json" || exit 1
done
cmp "$PRIVATE/answers-a.json" "$PRIVATE/answers-b.json" || exit 1
cmp "$PRIVATE/text-a.json" "$PRIVATE/text-b.json" || exit 1
python -u -m route_switch.worker run generation "${g[@]}" --checkpoint "$CHECKPOINT" \
    --out "$PRIVATE/direct"
```

For an interrupted direct pass, re-enter with the last externally recorded progress digest in `--resume`. Each completed unit covers one linked document or one complete six-view trial. After completion, use the final receipt for two independent analysis processes.

```bash
for pass in a b; do
    python -m route_switch.worker review generation "${g[@]}" --out "$PRIVATE/direct" \
        --complete "$COMPLETE_SHA" --aggregate "$PRIVATE/checked-$pass.json" || exit 1
done
cmp "$PRIVATE/checked-a.json" "$PRIVATE/checked-b.json"
```

Keep all working packets, observations, private paths and example metadata out of version control. The rechecks use the same data and training seed.
