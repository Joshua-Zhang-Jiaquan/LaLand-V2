# What the alignment comparison identifies

The original learned copy mechanism, including its reliability head, stays active. Replacing the alignment cue can change both the ranking over source positions and the total copy probability. Under the implemented [alignment head](../cycle_three/alignment.py), the learned trust coefficient multiplies the change in log-normalization of source scores. Disabling the copy path removes both effects. This experiment identifies their joint effect. Isolating a change in ranking alone requires a separate counterfactual holding the copy mass fixed on matched prefixes.

For each active question the original exact, first-token, NLL and applicable stale metrics must match the verified prior CPU replay. Matching these metrics does not establish token-by-token identity of two wrong completions. The registered bootstrap unit is a full source document within its language. There are only four per language per task.

In the [activation counts](evidence/coverage.json), `active_same_route` records eligible questions with no successful redirect from the provisional pair. An attempted lookup can keep the provisional pair even when it differs from the ordinary lexical order. This field does not measure native address equality.

Neither the supplemental answer scores nor the ordinary-text contrasts are independent confirmation. They use the same fixed development inputs that led to this diagnostic.
