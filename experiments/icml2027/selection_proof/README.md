# From Phase C scores to a confirmation registration

The read-only protocol `phase-c-selection-proof-v1` binds the complete independently reviewed Phase C evidence to one case-free confirmation proposal. It returns only SHA-256 commitments and the protocol name. It makes no scheduler calls and writes no approvals.

Supply the original absolute private and pilot roots and the four separately witnessed hashes from the [Phase C handoff](../phase_c_handoff/README.md). Use the full `evidence_sha256`, which commits the terminal reconciliation, worker measurements and scheduler bill. Use the [confirmation registration](../confirmation_training/README.md) pins for the intent and full packet. Parse private files through the existing strict JSON reader.

```python
import selection_proof

pins = dict(review=review, operation=operation, receipt=complete_sha, evidence=evidence_sha)
proof = selection_proof.endorse(
    private, pilot, packet, registered=registered, expected=expected, **pins
)
```

Independently review and retain `proof.sha256` and the separate proposed roster digest `proof.proposed`. Before admitting the cohort, require the following call to succeed using those approved pins. Pass the already verified `confirmation_training.registration.Registration` and the controller's open, exclusively locked `dispatch.lock` file. The function keeps the caller's lease open. Omit `lease` for standalone preflight.

```python
selection_proof.verify(
    private, pilot, registration, **pins, endorsement=approved_endorsement, lease=lease
)
```

The replay rebuilds the operation, checks the sole score attempt, verifies raw development shards and serving measurements, reconciles the terminal results and replays the original matched-budget ranking. The confirmation reader independently reconstructs the six-run proposal from canonical JSON. Every nominee, including held or failed arms, must match. The proof includes its own source hash. Keep inputs and the reviewed checkout immutable through admission. An endorsement proves consistency with the supplied pins. Independent review, resource checks and segment permits remain separate requirements.

Run the synthetic tests in the controller environment with one CPU thread.

```sh
python -B -m pytest -q -p no:cacheprovider experiments/icml2027/selection_proof/tests
```
