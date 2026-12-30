# Capture predictions before opening answer keys

[Approved comparison](../../../PLAN.md) · [Independent claim review](../claim_audit/README.md) · [Paired review](../confirmation/README.md)

This package provides in-memory interfaces for an authorized operator, custodian and reviewer. It has no data search, live reader, launcher, public exporter or submission path. The current evidence is a CPU rehearsal on invented inputs. No confirmation or test records have been opened.

## Why retain the distribution

The first-token target is unknown to the operator. An argmax can establish top-one accuracy after the key opens, but two distributions can have the same argmax and different losses. Each memory observation commits to all 248,070 log probabilities as contiguous little-endian float32, its prompt, branch outcomes, routing, checkpoint and source. A reviewer can recover first-token NLL from one coordinate without invoking the model again. The vector costs 992,280 bytes per case, or 1,984,560,000 bytes for 2,000 cases per distinct checkpoint. Twelve checkpoints at the two cost bases would require 23,814,720,000 bytes for these vectors alone. Plan separate storage for other private artifacts and replica space.

## Sequence of operations

1. **Custodian.** Finish the approved selection and training reviews. Lock the predeclared comparison, prompts, serving workloads and case inventory under separate custody. Use [custody.prepare](custody.py) for constructed memory prompts and [custody.verify](custody.py) to check placement, rejected draws, branch edits and answer order. Keep sources, prompts and targets private. Pass only prompt matrices to the operator at measurement time. The constructed prompts contain the planted evidence by design. Hiding the answer key is a procedural boundary and cannot make that evidence unknowable.
2. **Preflight.** Supply the audited training checkpoint roster for both matching bases to [plan.prepare](plan.py), with the independently authenticated registration, seal, inventory, prompt identities and handoff. Include a separate efficient serving checkpoint when required. The private plan binds the source, hardware, roles, 2,000 memory cases per distinct paired checkpoint, 200 strict-distance cases and ten serving workloads per serving checkpoint. Obtain its independent digest before capture. This metadata check assumes an eligible training roster. Only the full paired review can validate histories and matching.
3. **Operator.** Start [archive.Collector](archive.py) after sealing. Call [distance.capture](distance.py) for each memory cell and [serving.capture](serving.py) for each serving request. Use the committed input to the existing timing routine, with no answer references. It performs a separate full prefill and generates from the prefix only. The observer retains the already checked output during untimed accounting. Store the raw tuples in restricted storage as they are added to the collector. Its index is insufficient to restore the raw tuples.
4. **Freeze.** Close only after complete coverage. Authenticate the plan, returned index and witness externally. The witness holds the 200 strict-distance predictions at gaps above 262,144 and the serving predictions for each applicable checkpoint. Record the same UTC measurement window and witness digest for the claim receipt. Treat every digest and case-level artifact in this step as private.
5. **Independent review.** With a separate trusted reader, call `archive.verify_archive` to stream the tuples again and compare all hashes, without labels. After the authorized key release, use `distance.grade` and `serving.grade` to make the scored rows. Check each regraded row against the paired packet, including the first-token loss. Run the established [claim audit](../claim_audit/review.py) with the original independent pins and lazy readers. It checks paired evidence and the far outcome bits and serving correctness. It does not independently regrade every first-token NLL. Finally call `archive.link_review` on the accepted packet, using the same receipt, plan and index pins. It reconstructs the assigned checkpoint roster and rejects changed roles, observation windows and witness commitments.

These checks require independently trusted keys, clocks, identities, readers and checkpoint loading. The code cannot authenticate those facts on its own. No archive digest grants permission to run the experiment, release case data or claim a result.

## CPU rehearsal

From the repository root with the project dependencies available, run

```sh
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
python -m pytest --import-mode=importlib -p no:cacheprovider -q \
  experiments/icml2027/claim_capture/tests experiments/icml2027/claim_audit/tests
```

The synthetic transfer rehearsal covers 4,000 memory tuples and 20 serving cells. It uses a reduced invented distribution for that join. Separate tests cover the complete vocabulary, a tiny 16K model, controlled placements at 524K using offsets only, malformed evidence, timing replay, changed probabilities with an unchanged argmax and an exchanged roster. The H100 measurement records in this rehearsal are fixtures. No accelerator or 524K model evaluation was used.
