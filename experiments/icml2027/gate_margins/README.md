# Explain a registered promotion or hold

This is a read-only companion to the [independent gate replay](../cycle_four_audit/README.md). It requires the externally recorded predecessor and endpoint chain hashes. The original audit reconstructs all earlier decisions. This tool then independently recomputes the latest decision, including any required 131K probe, and lists each signed margin.

Each English and Chinese retrieval panel has 20 trials. The region count must reach 14, and the number of exact answers with the target present minus exact answers following removal must reach 2. The four ordinary 4K losses must each stay within 102% of the best prior primary reference for that domain. Equality passes. For a 524K panel, every evidence-to-target distance must exceed 262,144 positions.

The first reference is the canonical 16K panel at 8,834. A 65K or 262K primary pass requires a second 131K check against the **same earlier references**. A prior extra probe never replaces or augments that reference list. A primary failure leaves the extra probe unrun. The normal language scores continue to compare 4K and 16K even when the separate retrieval test uses a longer input. A gate pass cannot show that the model uses distant text for ordinary language prediction.

Run from the frozen analysis environment. Every report is hashed before and after replay. The output contains counts, loss summaries, margins and hashes. No prompt, answer, individual identifier or scheduler detail enters the result.

```sh
python -B -m historical_reader gate_margins --root "$CYCLE_FOUR" \
  --arm "$ARM" --step "$ENDPOINT" --registration "$INITIAL" \
  --previous "$PRIOR_GATE_CHAIN" --chain "$ENDPOINT_CHAIN"
python -BS -m unittest discover -s gate_margins/tests
```

The trainer and scheduler use their own registered checks. This module has no authority to release or modify a job.

## Publication check

The [decision table](DECISIONS.md) links each completed boundary to
[verified payload and sensor records](../boundary_snapshot/TABLES.md).
It recomputes the short-loss ceilings from previous primary controls,
checks the original region counts and removed-target arithmetic, verifies
extra-probe requirements, and rejects drift from the saved decision.
Recreating the underlying observations still requires the registered
private development evidence.

```sh
python -BS -m gate_margins.table | cmp - gate_margins/DECISIONS.md
```
