# Recheck the S17 lexical fallback

[Design](DESIGN.md) · [Synthetic cases and failures](SYNTHETIC.md) · [Development answers](../../../results/icml2027/screens/DIRECT-MATCH.md)

The [worker](worker.py) first reproduces the verified lexical and protected measurements, the training-only signature fit, all original switch decisions and their linked and natural aggregates on the relevant sample. It checks both prior sources and the [parent results](../route_switch/README.md). The two fallback rules share the lexical pointer proposal. The [decision module](decisions.py) verifies both historical routes from clean prefixes and sends only the visible page, two lexical pages, proposal and frequency table to the [guard](guard.py). The [independent scan](independent.py) does a literal substring search and recounts the page frequencies from the prefix. It must match for every decline. Neither implementation accepts targets.

The [answer comparison](generation.py) selects a complete recorded outcome for each policy. The protected route remains untouched on every joint acceptance. Probe counts and requested calls are logical policy costs. For the offline audit, each lexical pointer batch is rebuilt exactly even if the protected route was chosen on some rows. No claim of a speedup or live implementation follows.

For [ordinary language](text.py), each document contributes all last 256 positions. A uniform decision can use the authenticated parent total. A mixed document triggers fresh execution of its original two-row batch. Each replay checks all four route-document combinations and the twelve corresponding parent totals. Both short and long windows use exactly the same resampled document indices. Causal losses include the 224 positions per document that cannot receive extra ID mixture.

## CPU reproduction

From the repository root, set `PYTHONPATH` to the two experiment folders and the root as in the [joint check](../route_switch/README.md). Use its authenticated development packets, frozen S17 step-512 checkpoint, selector, separate frozen fit artifacts and an empty owner-only output directory. No held-out inputs or device execution are accepted.

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export PYTHONDONTWRITEBYTECODE=1
set -eu
python -m pytest --import-mode=importlib -q experiments/icml2027/direct_match/tests
python -m direct_match.worker identity generation
python -m direct_match.worker identity text
gen=bc8521af5a81406b0e7a10ea14c3faa7b20a7a15a2d58fd3168ea5df0ee4cfb3
txt=67f5c756395df36e3b3fdf78af9efb2a0500b558bedef18463bcaf8eaef6e973
common=(--data "$DATA" --selector "$SELECTOR" --gate-a "$FIT_A" --gate-b "$FIT_B")
for pass in a b
do
    python -m direct_match.worker analyze generation "${common[@]}" \
        --native "$GEN_NATIVE" --protected "$GEN_PROTECTED" --expected "$gen" \
        --aggregate "$PRIVATE/answers-$pass.json"
    python -m direct_match.worker analyze text "${common[@]}" \
        --native "$TEXT_NATIVE" --protected "$TEXT_PROTECTED" --expected "$txt" \
        --checkpoint "$CHECKPOINT" --aggregate "$PRIVATE/text-$pass.json"
done
cmp "$PRIVATE/answers-a.json" "$PRIVATE/answers-b.json"
cmp "$PRIVATE/text-a.json" "$PRIVATE/text-b.json"
```

The worker records no case identifiers or decisions in its aggregate. It checks the baseline means and interval endpoints against the published joint study, including language and task strata. A distinct calculation reconstructs the primary singleton net change directly from original lexical outcomes and the signed differences on original and removed cases. All 33 CPU checks passed. A complete exploratory result requires both ordinary-language lengths as well as the answer comparison.
