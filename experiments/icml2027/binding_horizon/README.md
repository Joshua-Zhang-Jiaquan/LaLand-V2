# Distant answers at a fixed 16K context

[Design frozen before replay](DESIGN.md) · [Earlier text result](../../../results/icml2027/screens/READ-HORIZON.md) · [Paired reference](../../../results/icml2027/screens/SHARED.md)

Reducing the additive read to the last 4,064 visible positions helped text prediction in S17. The open question is whether the older memory still helps when the answer needs a distant binding. This CPU study compares full and recent memory at fixed weights. All 38 training configurations stay unchanged.

| Read | Additive writes | Candidate pages |
|---|---|---|
| FF | Full | Full |
| RF | Recent | Full |
| FR | Full | Recent |
| RR | Recent | Recent |

The [reader](reads.py) always encodes the complete prefix. It compares the current route with independent lookup over raw committed pages. Restriction moves with the query. At the last position, a 32-token unrevealed answer block leaves 254 recent pages inside the 4,096-token span. Only selected writes inside that span are removed from the recent background. The [scorer](scoring.py) generates all four predictions first and then measures losses using the same teacher-forced inputs. It verifies FF against the sealed native generation record for every question.

The primary comparison is RF minus FF exact recovery on 512 linked questions. [Paired estimation](analysis.py) and an [independent check](independent.py) both use 10,000 stratified document draws. Search contrasts, six single-key conditions, and subgroups are exploratory. Neither equal observed counts nor an interval touching zero establishes equivalence.

## Reproduction

Run on a single CPU thread in the verified environment with the [common Python paths](../dispatch_guard/README.md). Use the original S17 step-512 checkpoint, existing development directory and the native generation packet from [shared_dev](../shared_dev/README.md). Keep packets, labels and all answers on private storage. Make each output directory's parent private before running.

```sh
export CUDA_VISIBLE_DEVICES=""
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m pytest -q -p no:cacheprovider experiments/icml2027/binding_horizon/tests
python -B -m binding_horizon.worker identity
expected=cb830cd4a5de89b0704da0166d6915738cdc02eab1c14a418edb08a6176388eb
common=(--data "$DATA" --parent "$NATIVE" --out "$NEW_PACKET" --expected "$expected")
python -B -m binding_horizon.worker preflight "${common[@]}" --checkpoint "$S17"
python -B -u -m binding_horizon.worker run "${common[@]}" --checkpoint "$S17"
```

Retain the last printed progress digest independently for a restart with `--resume`. After completion retain the separate completion digest. Check the same packet twice in clean processes. Each review verifies the native rows, coverage, primary effect and unchanged parent sources.

```sh
python -B -m binding_horizon.worker review "${common[@]}" --complete "$RECEIPT" --aggregate "$A"
python -B -m binding_horizon.worker review "${common[@]}" --complete "$RECEIPT" --aggregate "$B"
cmp "$A" "$B"
sha256sum "$A" "$B"
```

On December 30 the 22 generated tests passed and preflight verified 72 reference documents and 752 queries. This check establishes input compatibility only. No confirmation sample, training update or GPU is involved.
