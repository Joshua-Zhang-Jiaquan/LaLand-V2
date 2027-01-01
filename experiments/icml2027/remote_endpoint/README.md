# Paired distant-history check on the final training panel

This module is part of matched development for a successful cycle-four curriculum. It requires both wider stage receipts and the final F2 training checkpoint. It starts no training jobs and creates no new standalone benchmark.

**The [10B endpoint](TABLES.md) did not establish a language benefit
beyond 262K.** Giving F2 the whole history saved an estimated 0.01265
nats per target. Exchanging the opening increased loss by 0.01426.
Both 95% intervals include zero. The intact 524K view scored better on
average in English and worse in Chinese under both comparisons.

With the pointer disabled the two estimates were −0.00008 and +0.00034.
Holding the page addresses fixed gave −0.00066 for the linear effect.
Disabling the linear paths as well made the exchange invisible on all
10,240 loss values. A second query increased the exchange contrast by
0.00061 [0.00015, 0.00106], but its extra length gain remained uncertain.
This is a secondary pointwise result on one trained model. It changes
neither primary decision. The [aggregate](evidence/step-11778.json)
reproduced byte for byte from the twenty private reciprocal pairs.

[Registered design](DESIGN.md) · [Eligibility](eligibility.py) · [Observation](../matched_remote/observation.py) · [Paired effects](../remote_effect/__init__.py) · [Independent interval check](../remote_effect/check.py)

## What changes

The same final weights predict each continuation with the last 262,144 positions and with the full 524,288. The full-length intervention swaps the earliest 258,048 positions for a partner's text in the same language. This leaves a 4,096-position buffer before the shorter view, including the whole 256-token local writer receptive field. All exchanged tokens are more than 262,144 positions away.

The eligibility reader verifies all six training decisions from step 128 to 11,778 and both additional probes. It checks independent [checkpoint receipts](../boundary_snapshot/TABLES.md), actual primary and extra panel bytes, and every ordered full-input, crop and suffix digest. The same 40 constructed backgrounds and the same 10,240 targets are used throughout. The earlier checkpoint binds the **crop identity only**. Both causal scores come from step 11,778. The report compares the full CPU score with the corresponding GPU score separately.

The per-pair reader verifies ordered global and cropped page IDs and compares the fixed-page interventions. It records whether any decoder input changes in the negative control. The independent checks on the first pair of each language include direct prefill and future-label mutation. At one thread this protocol schedules 46,268,416 committed positions including the control passes. It calls the suffix decoder 422 times and projects 1,688 tiles of 64 logits rows. These are expected work counts. They exclude I/O, validation of metadata and data-dependent overhead.

## Verify without accessing an experiment

The tests use generated inputs, synthetic receipts and a small reader. Run from the experiment directory in the single-thread CPU environment of the [historical reader](../historical_reader/README.md) with GPU visibility disabled.

```sh
python -B -m pytest -q --import-mode=importlib -p no:cacheprovider \
  matched_remote/tests remote_effect/tests remote_endpoint/tests
```

## Reproduction after eligibility

Use the independently witnessed SHA-256 values of the two F2 boundary JSON files in chronological order, final training payload and final decision chain. Use a protected empty archive outside the repository. The following invocation is for the registered training development panel only.

```bash
matched_development() {
  python -B -c 'from historical_reader import launch
import sys
launch(["-m", "remote_endpoint.run", *sys.argv[1:]])' "$@"
}
inputs=(--root "$ROUND_FOUR" --pilot "$PILOT" --private "$ARCHIVE"
        --pins "$BOUNDARY_11650" "$BOUNDARY_11778"
        --checkpoint "$F2_11778_SHA256" --chain "$FINAL_F2_CHAIN")
matched_development "${inputs[@]}"
matched_development "${inputs[@]}" --receipt "$FINAL_RECEIPT" --replay
```

For interrupted work supply only the latest witnessed prefix receipt with the same inputs. A replay requires all 20 reciprocal pairs. Publish only the aggregate after checking an exact replay. The native comparison and the controlled linear-memory result use separate criteria. Neither authorizes a new phase. A successful constructed-history test would still leave the question of uninterrupted long documents unresolved.

## Reading the final comparison

The [aggregate reader](table.py) binds the final measurement to the
previously fixed run header, both endpoint checksums, the decision chain
and [source coverage](../donor_65/coverage.json). It checks the language
and slot averages, algebra of the effects, routing counts, disabled
control, CPU comparison and the original decision. The private replay
above verifies the actual bootstrap intervals.

```sh
EVIDENCE_SHA=fafb4781809b22d609156bfe9491625212d00adaf46b5e02966bb81e24290335
python -BS -m remote_endpoint.table --sha256 "$EVIDENCE_SHA" | cmp - remote_endpoint/TABLES.md
```

The two native tests address different questions. Cropping resets position,
memory and background counts. Prefix exchange keeps the token count fixed
and tests the identity of the opening. Neither language has a target with
262,144 prior tokens in its own continuous source record on this panel.
