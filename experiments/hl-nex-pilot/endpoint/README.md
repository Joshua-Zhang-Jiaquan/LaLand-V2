# Paired pilot endpoint

The [step-2,000 decision](../../../results/hl-nex-milestone/DECISION.md) was inconclusive on development data. Complete both arms to update 3,815 conditional on the 120-update replay passing. Keep seed 42, 4K windows, the original 3,815-step learning-rate horizon, 128 windows per update, the same split and the same token masks. The earlier jobs ran on dedicated eight-H100 allocations. The endpoint uses one such node at a time. This experiment does not use confirmation or test examples.

## Preconditions

Reconstruct the [pilot source](../README.md) and retain the original private pilot root, importer, packed store, raw data, wheel cache and training history. Put the earlier control helpers and reconstructed source on the Python path for offline analysis. The milestone evidence directory holds the paired comparison, the matched L-only continuation under `l01` and the verified 120-step replay under `r01`. The training scripts take a separate empty destination per job. Check every payload hash and pass the verified manifest digest as the pin.

[extend.py](extend.py) checks the preselected statistical decision, the replay, the saved run, the model and training configuration, the target and the foundation. It writes an auditable import with identical payloads. Both arms use 8 windows per GPU and two accumulation rounds. This preserves rank ownership and the 524,288-position global update. L-only also runs a disposable [16 × 1 versus 8 × 2 gradient check](low_gradient.py) before qualification. The H/L parent has already migrated during the recovery run.

## Execution

Within the eight-H100 allocation, use the matching command for that arm. The step-2,120 checkpoint continues H/L after the replay and the step-2,000 checkpoint continues L-only.

```bash
bash finish.sh "$HL_OUT" "$PILOT_ROOT" "$RAW" "$WHEELS" "$MILESTONE" iterative \
    "$MILESTONE/r01/iterative/step-00002120" "$HL_PIN"
bash finish.sh "$LOW_OUT" "$PILOT_ROOT" "$RAW" "$WHEELS" "$MILESTONE" low \
    "$MILESTONE/l01/low/step-00002000" "$LOW_PIN"
```

The hardware probe, profile and restore checks repeat on each actual allocation. Where node-local storage permits, qualification checkpoints are temporary. The final run retains the qualification receipts, training logs, checkpoint indices and complete training endpoints in shared storage. The launcher verifies all endpoint payloads after the separate development scoring pass.

## Analysis

```bash
PYTHONPATH="../controls:$PYTHONPATH" python compare3815.py \
    "$PILOT_ROOT" "$EARLIER_CONTROL" "$MILESTONE" "$HL_OUT" "$LOW_OUT"
```

[compare3815.py](compare3815.py) uses the same 32 development windows and pairs document, offset, mask and active target count. It recomputes macro CE and the 10,000-draw paired bootstrap. Timing joins the nonoverlapping recorded intervals, including replay updates 2,001–2,120 exactly once. Compare training costs at equal positions and compare the L-only endpoint with the nearest H/L checkpoint by realized GPU-hours. The latter has a discrete cost mismatch and cannot establish exact equal-compute superiority.

A positive development lower bound would support further screening. Promotion requires independent confirmation across seeds and a cost decision. Report direct feedback, shuffled plan and archive interventions separately. The code here has no automatic training beyond the pilot.

## Deployment check

The first endpoint allocation exited while importing the comparison helpers before any optimizer update. A local rehearsal had the earlier controls directory on the Python path. The isolated launcher lacked that entry. The endpoint now bundles [compare.py](compare.py), byte-identical to the [original paired helper](../controls/compare.py). On the retry, the launcher imports the bundled module directly. Both imports and both pinned checkpoint preparations passed a rehearsal using only the production source, pilot root and offline wheel directory on the Python path. The endpoint CPU tests also passed in that environment.

## L-only restart and evaluation

H/L finished all 3,815 updates with development CE **3.224376**. All checkpoint payloads passed checksum verification. [Disabling feedback at this endpoint](../../../results/hl-nex-milestone/gate3815.json) changed BF16 CE by −0.00000734 with a paired 95% interval of [−0.000122, +0.000088]. The interval includes zero. L-only encountered a storage failure while saving step 2,500. Use the [verified step-2,250 restart and split-log analysis](resume2250/README.md) for this run. The original uninterrupted analysis above applies to jobs with a single L-only continuation log.

A second storage failure interrupted the step-3,815 L-only save. The [final restart from 3,750](resume3750/README.md) adds node-local checkpoint writing, shared space reservation and analysis across all three L-only intervals. Use this version for the paired endpoint.
