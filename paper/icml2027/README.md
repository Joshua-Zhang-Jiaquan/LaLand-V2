# Anonymous ICML 2027 working draft

[Compiled working draft](main.pdf) · [Prior work and claim limits](PRIOR_WORK.md) · [Figure generator](figure.py)

The draft has not been submitted. The review footer comes from the official template. The manuscript reports development and synthetic measurements, plus a separate training-only comparison of two rules for accepting copies. The paired development results cover routing, the frozen reader, a protected-search H100 replay, tied and untied state updates, an eight-cell architecture comparison, prefix interventions, fallback after declined lookups and the separate effects of recent state and recent page search. The screens use one training seed. The appendix covers all five autoregressive attention controls, four ways to handle overlap and the timing and coverage of sparse reads with trained embeddings. Synthetic H100 operator checks cover lengths up to 65,536 positions. A separate four-model training comparison now covers 10B positions per model through the 524K stage. Confirmation remains outside this draft. Human verification and a final anonymity review are pending. No submission or release is authorized by this directory.

## Author checks for the 2027 deadline

On December 31 the [official calendar](https://icml.cc/Conferences/2027/Dates) listed that date as the suggested deadline for creating OpenReview accounts. Before registering an abstract, verify all profiles, the final author list, [quotas and reciprocal reviewer designation](https://icml.cc/Conferences/2027/ReciprocalReviewingAndSubmissionQuotas). The author list closes with abstracts on January 14. The [full submission](https://icml.cc/Conferences/2027/CallForPapers) and supplement are due January 22. The fee or applicable waiver is due January 28. Dates use Anywhere on Earth.

Reviewers should be able to distinguish training diagnostics from confirmation. Before any external release, the authors need to verify sources, numerical claims, anonymity, impact and a detailed [AI disclosure](https://icml.cc/Conferences/2027/UseOfGenerativeAIByAuthors) covering research, code, analysis and writing. This is an internal research draft. The dates confer no authorization to register or submit.

## Build and review

Use the [ICML 2027 call](https://icml.cc/Conferences/2027/CallForPapers), [author instructions](https://icml.cc/Conferences/2027/AuthorInstructions), [generative AI policy](https://icml.cc/Conferences/2027/UseOfGenerativeAIByAuthors) and [official style bundle](https://media.icml.cc/Conferences/ICML2027/styles/icml2027.zip). The review draft uses the anonymous default mode. The official styles are external dependencies. In a clean build directory copy the TeX files, bibliography and results directory, then extract the official style and bibliography style beside main.tex.

| Artifact | SHA-256 |
|---|---|
| icml2027.zip | c0e73471172b87e63511fb402efa7aa705fe485942c206648d670304a63d8f31 |
| icml2027.sty | ae6767d55ac414ed7dcfa51d6c2cd14e4a29ca19f02e9d300e60549639905844 |
| icml2027.bst | 0ec3d5eb9b02efb7e0b44a32f3775882f42a743d0bdc618f34e6936309b98764 |

    pdflatex -halt-on-error main.tex
    bibtex main
    pdflatex -halt-on-error main.tex
    pdflatex -halt-on-error main.tex

Confirm eight main pages or fewer, all body floats before the references, a legible bibliography and an appendix in the same PDF. Check embedded metadata, anonymous author block, links, figures and supplementary material. Revisit the impact and AI disclosure statements after any substantive changes. Human authors must verify the full research record and the precise scope of all AI assistance.

## Results interface

Run `python language_records.py --render` for the ordinary-text comparison and its rare-activation sensitivity calculation. Run `python lookup_records.py --render` for the separate development replay with the training-fitted rules. Run `python frequency_records.py --render` to compare the original, adjusted and guarded probabilities on training packets. Both inserts keep the standalone proposal and generated answer results separate.

Run `python placement_records.py --render` for the placement appendix. It reconciles the original acceptance counts, paired displacement results and information limits for readers equivariant to ID relabeling at fixed auxiliary input. These are constructed edits on training questions.

Run `python value_records.py --render` to rebuild the retained-value subsection. Its four sources cover the generated failure cases, two CPU timing repetitions and an eight-document check with trained S17 weights. The 4K and 16K measurements repeat the same documents.

Run `python operator_records.py --render` to rebuild the CPU appendix from seven pinned receipts. It reconstructs stress errors, process-time ratios, snapshot sizes, selected-page reads and prompt writes. The hardware comparison is separate. The [precision study](../../experiments/icml2027/wide_scan/README.md) uses four additional records to compare the gradient probes, arithmetic at longer prefixes and the CPU cost of widening two parts of the computation. The [CPU accounting](../../experiments/icml2027/packed_prefill/README.md) includes the negative short-prefix result.

Run `python shared_records.py --render` to rebuild the single-search comparison. It reconstructs the four linked counts, checks the binary transitions against separate retrieval, and verifies the paired interaction, abstention and posting counts.

Run `python copy_records.py --render` to reproduce the additional reader appendix. It verifies the shared checkpoint and CPU conditions, recomputes task totals and the equal-domain NLL decomposition, and checks the training-only gate against its ranking and target-support counts. It uses seven fixed aggregates, including the existing lexical checkpoint and the training-only comparison of overlap counts and affine scores. The extra reader performs another search. These results carry no evidence of a serving speedup or a validated 524K context.

Run `python state_records.py --render` to reproduce the state section, its appendix table and Figure 3. The source pins cover six frozen endpoint reports, six paired trajectories, the teacher preparation receipt and the CPU initialization replay. The lexical endpoint is shared with the routing insert. Figure 3 uses one versus two applications of the same cell (S31 and S21). Matplotlib 3.9.2 rendered the archived PDF and SVG. The checker pins their exact bytes. Inspect changed renderings before updating the figure hashes.

The first trainer-clock crossing and the equal-exposure endpoint use different checkpoints. The table uses each trainer's exit hours, adding the separately measured pre-save teacher charge to both dependent recipes. The finalist clock uses the pre-save student crossing and follows a distinct rule. These comparisons remain exploratory.

Run `python decoder_records.py --render` for the decoder and prefix inserts. This step needs Python 3.10+ and the standard library. It reads the nine additional public inputs in results/decoder.sha256 and shares six reports, the S21 versus S17 trajectory and the initialization audit with the state renderer. It recomputes all 147 H/L factorial point estimates from aggregate cell means, checks the 84 simple contrasts and intervals against the paired trajectories, and verifies the native prefix replay against the original aggregate outcomes in each domain. Joint bootstrap limits come from the pinned factorial and prefix records. Marginal intervals alone cannot reproduce them. The full analysis adds 15 pins in results/stack.sha256. It reconstructs 399 estimates from the eight reports, checks 252 simple contrasts and intervals against 12 trajectories and verifies that the four original H/L cells are identical across designs. These counts include repeated time points and contrasts on the same samples. The checks also reconcile the training clocks, CPU initialization, trainable parameter counts and the synthetic operator results. The full design was specified during the first two flat runs, after observing all four hierarchical outcomes. All inferences remain exploratory.

Run the standard-library checks from this directory.

    python decoder_records.py --render
    python stack_records.py --render
    python copy_records.py --render
    python shared_records.py --render
    python operator_records.py --render
    python precision_records.py --render
    python value_records.py --render
    python placement_records.py --render
    python lookup_records.py --render
    python frequency_records.py --render
    python language_records.py --render
    python joint_records.py --render
    python read_records.py --render
    python loop_records.py --render
    python gate_records.py --render
    python coverage_records.py --render
    python correction_records.py --render
    python window_records.py --render
    python cycle_four_records.py --render
    python reach_records.py --render
    python long_records.py --render
    python index_records.py --render
    python serving_records.py --render
    python fixed_records.py --render
    python -m unittest -q test_decoder_records test_stack_records test_copy_records test_operator_records test_shared_records test_value_records test_placement_records test_lookup_records test_frequency_records test_precision_records test_language_records test_joint_records test_loop_records test_read_records test_gate_records test_window_records test_correction_records test_coverage_records test_cycle_four_records test_reach_records test_long_records test_index_records test_serving_records test_fixed_records test_inventory
    python verify.py

The independent graph checks require NumPy. The [operator verifier](../../experiments/icml2027/long_probe/README.md) checks the registered source identity, full safety schema, thresholds and timing arithmetic. Run these commands from this directory.

    PYTHONPATH=../../experiments/icml2027 python -m factorial_dev.verify ../../results/icml2027/screens/factorial-hl.json
    PYTHONPATH=../../experiments/icml2027 python -m factorial_dev.verify ../../results/icml2027/screens/factorial-full.json --full
    ROOT=$(cd ../.. && pwd -P)
    python -I -B "$ROOT/experiments/icml2027/long_probe/qualify.py" \
        --source-sha256 3fecb7321017d9a82e108bb7b927a98400675326d02623a5ed27b258f136078a \
        --verify-summary "$ROOT/results/icml2027/qualification/memory-65k/summary.json" \
        --summary-sha256 288b9ecd0a2ee861eb9df8c7532bc5215e54e5a7314fc7e2ab0a736d533ff1c2

The main file loads results/phase_a.tex, results/routing.tex, results/state.tex and results/decoder.tex, which includes results/stack.tex. The appendix loads results/state_detail.tex, results/decoder_detail.tex with the generated flat rows and stack contrasts, results/copy_detail.tex, results/shared_detail.tex, results/lookup.tex, results/placement.tex, results/frequency.tex, results/safety.tex, results/operator_detail.tex and results/value_detail.tex. Regenerate the second insert and Figure 2 with `python screen_records.py --render` from this directory. The template uses the inputs listed in results/routing.sha256. The generated table and figure should be checked against the originals before uploading a PDF. Run `python paper/icml2027/figure.py` at the repository root to regenerate the single-column figure in results/phase_a.pdf. It plots the wrong-minus-correct masked loss and paired 95% intervals for A-128, B-128 and B-4736 from the three diagnostic aggregates. The horizontal axis includes zero. Increasing positive values favor correct pages. The plot excludes identifying metadata. The pilot section compiles without its figure.

Run this check from this directory after integration with the published aggregate directory.

    python verify.py --phase-a ../../results/icml2027/phase-a

[Cycle four](results/cycle_four.tex) distinguishes a second query over the same memory from repeating a learned transition. Its reproducibility check uses eight public aggregates. It includes the matched four-reader step 10,496, the later flat comparison at 10,880 and the separate revision test at 8,954. Training-hour totals in that table include saved work from interrupted jobs. Use the [closed allocation ledger](../../experiments/icml2027/stage_account/TABLES.md) for training credit.

[Language quality and distant history](results/reach.tex) uses eight more records. It compares all four readers after 65K training, checks the optimizer-time estimate against both observed endpoints and distinguishes the overall cache improvement from the effect of its oldest entries. The 36 pairs at 131K come from later training packets. They describe the model before 131K training and cannot guide model selection. The native Qwen comparison uses a separate 16-text development panel.

[Training through 131K](results/long_training.tex) compares training exposure and observed optimizer time. Nine new records connect ordinary 16K language loss, the 131K development panel, a shared 4K comparison with Qwen3.5-4B and the paired source intervention. Read the estimates alongside the 65K results. Training time, examples and window length all change.

[The same evaluation length across two stages](results/fixed.tex) checks both 131K evaluations against the same histories, preserving the distinction between absolute loss and improvement from longer input. Its 17 additional files include the study aggregate, eight decision summaries and the eight checkpoint receipts.

[Exact matches at distance](results/guarded.tex) uses five records on the same training histories. The bound concerns cumulative regret against a specified shorter index. It cannot guarantee a gain on most sequences. [Serving cost](results/serving.tex) uses four separate CPU records. It distinguishes one-thread timings under fixed prompts from numerical checks and makes no extrapolation to H100s.

[The four-reader table](results/four_way.tex) and [the common-cost comparison](results/endpoint.tex) use the same verified records. The stage inventory binds the gate receipts, checkpoints, training clocks, ordinary and constructed targets, and shared 4K comparison. The final comparison at step 11,778 estimates a 0.419% reduction for F2 over F1 on ordinary text at the same optimizer cost. Its 95% interval [0.229%, 0.603%] spans the 0.5% target. All four packed-text losses rose on average when expanding 4K to 524K. The [literal lookup control](../../experiments/icml2027/literal_control/README.md) separates planted originals beyond 262K from local revisions. The checker reconstructs both distances and validates all three language groupings against the pinned audit and the two checkpoint reports.

The [continuation replay](results/continuation.tex) adds four records on 20 matched pairs. The [two continuous training sources](results/distant.tex) and [serving diagnostics](results/compact.tex) together add nine more, including two checkpoint receipts shared with the earlier studies and counted only once. The small source comparison, ordered index verification and synthetic timing results have different interpretations. No control opens sealed data.

Rebuild the new tables from the published aggregates with these commands. The main check also checks the stage pin file separately. It does not recover private labels, draws or full-precision time series.

~~~sh
python -BS exposure_records.py
python -BS arithmetic_records.py
python -BS four_way.py | cmp - results/four_way.tex
python -BS endpoint_records.py --through 11778 --pins endpoints.json --render | cmp - results/endpoint.tex
python -BS continuation_records.py
python -BS -m unittest -q test_inventory test_backoff_records test_ordinary_records test_calibration_records test_query_records test_read_control_records test_arithmetic_records test_exposure_records test_four_way test_endpoint_records test_compact_records test_distant_records test_continuation_records
python -BS verify.py
~~~

The [arithmetic appendix](results/arithmetic.tex) adds five aggregate files and shares two checkpoint records with the earlier joint retrieval analysis. Rebuild it with `python -BS arithmetic_records.py --render`. The [protocol and replay instructions](../../experiments/icml2027/sums_262/README.md) distinguish the single-prompt predictions from matching with the correct digit set supplied.

The [paired query analysis](results/query.tex) contrasts the second read in flat and H/L models with within-panel simultaneous bands. It reuses the [analysis of four readers](../../experiments/icml2027/reader_interaction/DESIGN.md) and checks earlier point estimates and marginal intervals. Reproduce the table using `python -BS query_records.py | cmp - results/query.tex`.

The [read controls](results/read_controls.tex) add three records and reuse the final F2 checkpoint receipt and window comparison. Run `python -BS read_control_records.py | cmp - results/read_controls.tex` and `python -BS -m unittest test_read_control_records`. The checker reconciles both GPU baselines, checks sign-count constraints and effect arithmetic, and rebuilds 2,112 generated page selections and feature inventories. The paired limits and fitted losses come from the pinned aggregates. No classifier fitting, checkpoint access or neural inference enters this replay.

The [524K comparison](results/opening.tex) links the endpoint to the [neural prefix exchange](../../experiments/icml2027/remote_endpoint/TABLES.md), [sensitivity to single pairs](../../experiments/icml2027/opening_influence/TABLES.md) and the [external index](../../experiments/icml2027/remote_length/TABLES.md). All three refer to the same 40 packed histories and the same F2 checkpoint. Run `python -BS opening_records.py | cmp - results/opening.tex` and `python -BS -m unittest test_opening_records` to check the published measurements and bindings.

The [index controls](results/index_final.tex) compare the small neural window with a full sparse index, local lookup, and two ways to carry matches forward. Run `python -BS index_final_records.py | cmp - results/index_final.tex` and `python -BS -m unittest test_index_final_records` to reconstruct the gains and simultaneous bands. The bootstrap radii are recorded observations.

The [short-key appendix](results/backoff.tex) adds two records and reuses the final exact continuation and shared text controls. Run `python -BS backoff_records.py | cmp - results/backoff.tex` and `python -BS -m unittest test_backoff_records test_inventory`. The renderer verifies both published records and their parents, reconstructs gains and simultaneous bands from the two recorded radii and checks both failed criteria. Recomputing radii or paired percentiles needs the original paired observations.

The [ordinary follow-up](results/ordinary.tex) adds four records. Run `python -BS ordinary_records.py | cmp - results/ordinary.tex` and `python -BS -m unittest test_ordinary_records test_inventory`. The renderer checks 240 development documents in aggregate, reconstructs four simultaneous bands from their published radius and reconciles the vote contributions against the 4K neural baseline. It verifies the two separate training-source signs and recomputes CPU and wall timing summaries from all 48 generated requests. The published [timing record](../../experiments/icml2027/adaptive_latency/result.json) and its SHA-256 bind the 10,000-draw percentile interval. This standard-library check does not repeat the NumPy resampling.

The [final reader diagnostics](results/memory.tex) add four public records. The [equal-read scores](../../experiments/icml2027/first_read/TABLES.md) compare trained weights at the same exposure. The [paired CPU timings](../../experiments/icml2027/first_latency/TABLES.md) use generated inputs. The [linear memory intervention](../../experiments/icml2027/remote_association/TABLES.md) and [sparse horizon mixtures](../../experiments/icml2027/horizon_evidence/README.md) reuse the packed development panel. Run `python -BS memory_records.py | cmp - results/memory.tex` and `python -BS -m unittest test_memory_records test_inventory`. These checks reconcile the pinned aggregate arithmetic, cumulative loss bounds and paired timing summaries. They require no model, timing rerun or private examples.

The [calibration appendix](results/calibration.tex) adds five study aggregates and two training-source eligibility records. Run `python -BS calibration_records.py | cmp - results/calibration.tex` and `python -BS -m unittest test_calibration_records test_inventory`. The checker rebuilds effects and joint bands from the measured levels, critical values and scales or radii. The aggregate hashes bind pair counts, bootstrap outputs and eligibility receipts. The [direct follow-up](../../experiments/icml2027/lookup_effect/DESIGN.md) compares history gains using known development means. Only the swap difference excludes zero with the standardized bands. Both unscaled bands include zero.

### The matched 64-history panel

The [contextual reader](results/context.tex) scored 2.640240 nats per target. Its advantage over calibrated copy was 0.400720. Its comparison against a separate confidence fit remains unresolved. The [history analysis](results/history.tex) separates providing the decoder with more tokens from providing them to the lookup. The [neural intervention](results/query_intervention.tex) then changes the number of trained F2 queries at inference, holding the external reader fixed. The 16K benefit of adding that neural query had a simultaneous upper limit below 0.001 nats.

The [transferred blend](results/blend.tex) combines two external forecasts on one decoder and adds 88 correct next-token predictions. These are offline, teacher-forced comparisons on the same 64 reused texts. Conditioning, normalization, the alternative fit and the candidate search all incur costs. A 62-token shortlist limits one stage of the computation. We have no serving-speed claim for this path.

### Follow-up comparisons

Four additions separate the latest findings. The [inverse update](results/streaming.tex) saved process CPU time for the memory and scoring operation. That operation excludes neural inference and search. The [key comparisons](results/addresses.tex) measure the cost in prediction loss of using 40 bytes per earlier key. The [opening comparisons](results/passage.tex) test earlier passages on ordinary and packed histories. The [stopping and overlap comparisons](results/retrieval.tex) report the tradeoff between skipping queries and retaining quality. The shifted histories in the overlap check require a separate comparison.

The main checker links each new number in the body to its source. The generators check the reported intervals against published aggregates. Underlying bootstrap draws, trimmed pairs and per-prefix maxima cannot all be reconstructed from those aggregates.

The [joint endpoint](results/reader_endpoint.tex) separates a frozen external blend from later training. The [sparse update](results/reranker.tex) and [archive study](results/archive.tex) measure the quality lost when the candidate set or the representation of past states changes. The [service comparison](results/service_cost.tex) measures whole requests for 33 supplied tokens. The [ridge comparison](results/ridge.tex) times a separate reader operation with prepared inputs. The latter cannot establish an end-to-end speedup. Both use CPU timing.

At the final common optimizer budget, F2's gain over F1 differed by just 0.000009 nats between 16K and 4K. The interval spans zero. The verification script recomputes that comparison from the already pinned endpoint. Keep the role of additional context separate from the overall gain at each width.

Use the following checks from `paper/icml2027`. They reconcile thirteen inserts against 86 additional inputs. The blend also reads the pinned contextual baseline. The main checker links the 16K F2 score receipts, the source hashes and the shifted suffixes. The detailed pilot routing and recovery counts are checked in the corresponding body sections.

```bash
for name in context history query_intervention blend reader_endpoint reranker archive service_cost ridge \
  streaming addresses passage retrieval
do
  python -BS "${name}_records.py" | cmp - "results/${name}.tex"
done
python -BS -m unittest -q test_context_records test_history_records test_query_intervention_records test_blend_records \
  test_reader_endpoint_records test_reranker_records test_archive_records test_service_cost_records test_ridge_records \
  test_streaming_records test_addresses_records test_passage_records test_retrieval_records test_inventory
python -BS verify.py
```

The checker reads 11 pilot aggregates, one synthetic order probe and 362 additional unique records. It verifies their hashes, reconstructs the measured rows, expands the TeX inputs and checks the 68 tables and 392 rows in the draft. It also checks pilot identities, abstract effect sizes, bibliography keys and cross-references. It does not reproduce the original per-document resampling, verify all prose or replace PDF review. Update pins only after independently verifying changed records. Keep aggregate hashes and this working log out of an anonymous supplement if they could identify the source.

| Evidence | Aggregate files | Scope |
|---|---|---|
| Suffix loss and context benefit | score-pilot.json | A/B step 128 at equal positions, B step 4,736 as later follow-up |
| Single-key routing and interventions | diag-a128.json, diag-b128.json, diag-b4736.json, paired-pilot.json | Paired development documents, masked answer loss |
| Plan reset | attention-b4736.json | Overlapping CPU replay, analyzed separately |
| Linked causal answers | score-pilot.json | Per-token loss, per-query exact, per-page retrieval |
| Synthetic supervision | tiny-gain.json, tiny-evidence.json, tiny-loop.json | Deliberately simple repeated targets |
| Synthetic pointer | tiny-copy.json, tiny-copy-loop.json | Fixed-weight head ablation and shifted pages |
| Pilot boundary | endpoint-8834.json, score-pilot-16k.json | End of the original 16K curriculum |
| Objective | objectives.json, score-objectives.json | Selection and later independent serial replay |
| Route and pointer | anchor.json and four component reports | Complete evidence and generation on the same 512 linked questions |
| Protected pair | conditional-coverage.json, conditional-cpu.json and conditional-h100.json | Reconcile input and checkpoint digests, then pair losses and generation within each backend |
| State depth | trajectory-31-21.json and both endpoints | Matched parameter count, training exposure and early alarm with overshoot |
| Other state recipes | trajectory-21-17.json, trajectory-22-21.json, trajectory-23-21.json, trajectory-24-22.json, trajectory-24-23.json and corresponding endpoints | Local, persistent and latent interventions |
| Decoder and cell | factorial-hl.json, trajectory-25-17.json, trajectory-26-21.json, trajectory-26-25.json, S25 and S26 reports | Shared document draws and exploratory contrasts at fixed positions and first alarms |
| Stack, decoder and cell | factorial-full.json, S27–S30, eight additional trajectories | Complete 2 × 2 × 2 exploratory screen and the change in 4K versus 16K benefit |
| Second address reader | selector-generation.json, selector-text.json, copy-calibration-training.json, copy-calibration-ordering.json, copy-support.json and signature-gate.json | Frozen two-reader generation, collateral language loss and training-only copy decisions |
| Single shared pair | shared-generation.json, shared-transitions.json and copy-calibration-generation.json | Recompute the four-cell interaction from matched outcomes. Compare binary correctness and likelihood with separate search. |
| Joint decision | joint-generation.json, joint-text.json and joint-direct.json | Check the exact and first-ID margins, matched answer loss, direct decisions and the cost of declining a proposal. |
| Phrase postings | phrase.json and phrase-natural.json | Check whether an intervention preserving direct synthetic replies also finds evidence in ordinary documents. |
| Tied and untied model | s21-local-s42.json, s33-untied-s42.json and paired.json | Rebuild the paired text and answer effects. Check only the 33–21 contrast and metadata in the growing table. |
| Read interventions | read-horizon.json and direct-match-generation.json | Verify routing changes, document gains, answer counts and fallbacks on development cases. |
| Local loop at inference | s21-loop-generation.json, s21-loop-transitions.json and s21-loop-text.json | Compare projection and tied updates on text and generated answers. |
| Gates and retrieval | memory-gates.json, six gating endpoints, S15, S17 and paired.json | Rebuild the count interaction and the change from recent to lexical access. |
| Query timing and index coverage | route-control-37.json, route-control-38.json, coverage-37.json and coverage-38.json | Reconcile indexed and exhaustive rankings, common-pool and key controls, and the first-read counts against GPU aggregates. |
| Short-key continuation | backoff_state/result.json and backoff_shared/result.json | Keep the four packed controls separate from the five short-text gains. Qwen retains the lowest adaptive loss on the 16 texts. |
| Calibrated lookup | calibrated_cache, lookup_effect and shared_calibration | The 240 ordinary documents support both history comparisons with 4K neural input. Only the separate 16 shared texts measure gains in bits per byte. Qwen retains the lowest average loss there. |
| Shifted development comparison | context_trial, history_profile, refinement_trial and query_profile | Hold model, reader or lookup fixed in separate tests. The 64 histories have a different cut from the 240-history study. |
| Frozen external blend | mixture_transfer | Fixed coefficients, single hidden-state stream and true prefix. Compare the trained variants at the same mixture weight. |
| Distant openings | archive_calibration, distant_opening and tail_scope | All joint bands span zero beyond 262K. Separate the 20 constructed pairs from the 20 training-record pairs with a distinct predictor. |
| Ordinary backoff | ordinary_backoff/result.json and repeat_contribution/result.json | Short keys helped at 4K. Both simultaneous intervals for additional history include zero. The post hoc token split uses the native 4K baseline. |
| Generated request costs | adaptive_latency/result.json | One CPU thread with three prompts and eight supplied tokens. The ratio uses paired times through eight predictions. |
| Distant state direction | direction_cases/result.json | Mixed loss effects across two training sources at the earlier F2 checkpoint with direct copying disabled. |
| Frozen F2 second query | endpoint_correction/evidence/F2.json | Paired CPU development effects at 4K and 16K. Keep GPU drift separate. |
| Online inverse and fitted corrections | ridge_inverse, ridge_inverse_cost, signed_error, list_student | Keep prompt construction and updates in the memory timing. Report failures to transfer the stronger teacher. |
| Precision and representation | dot_code, prompt_codes, lexical_residual | Compare like histories and charge all shared tables. Separate budget failures from prediction losses. |
| Evidence in the opening | vote_state, region_trust, passage_read, passage_trust | Reused development pairs. Require useful intact evidence and robust distance comparisons together. |
| Adding passages to matched readers | passage_overlap | Preserve the shift in the evaluation cut and keep the three anchors distinct. |
| Equality from raw pages | pair_access/result.json and pair_probability/result.json | Generated softmax classifiers. Preserve the failures with displaced values, unseen IDs and distractors. |
| Corrected memory | S08, S18, S19, S20 and paired.json | Check the two subtraction orders, duplication, eviction, mass audit and region bound. |
| Ordinary text and local reach | ar-control-34.json through ar-control-38.json, attention-34-35.json, window-reach.json, S34 through S38 and query-timing.json | Contrast autoregressive readers. Verify call counts, the window reach bound and the synthetic first-route timing test. |
| Selective copying | signature_dev/generation.json and shared generation records | Count generated answers and proposal accuracy separately. |
| Prefix frequency | prefix_counts/evidence.json and guarded_counts/evidence.json | Distinguish the fitted shuffle from the fixed inverse exponent. Keep the majority of higher-loss rows visible. |
| Placement | position_control/evidence.json, placement_bound/evidence.json and original signature counts | Keep the acceptance losses separate from symmetry ceilings. |
| Signed values | value_check/evidence and value_sample/evidence.json | Contrast constructed failures with matched FP64 omission at 4K and 16K. Keep repeated reads separate. |
| Synthetic operator safety | qualification/memory-65k/summary.json | Independent verification of 33 operator checks including eight failures and zero training updates |
| Clock accounting | timing-full.json, timing-hl.json and state-clocks.json | Steady training, validation plus synchronization, pre-save endpoints, trainer exit and allocation |
| Prefix intervention | prefix-order.json | Native masked checkpoints only, 256 natural continuations and 32 distant binding trials |
| Teacher charge | teacher-clock.json | Match both student reports and the frozen step-128 teacher |
| Initialization | [initial_weights/cpu.json](../../experiments/icml2027/initial_weights/cpu.json) | Reconstructed named tensors and recipe digests on CPU. Original GPU initialization was unavailable for comparison. |

The procedural label Initial counts fully masked top-1 choices at slot zero. The predicted answer is scored after the full reveal. The reported CPU BF16 pointer-route comparison uses CPU baselines throughout. The hardware reader replacement stays paired on H100s. The early one-hour alarms include validation overshoot and do not qualify for finalist selection.

The [four-distinct-token probe](../../experiments/icml2027/architecture/BINDING.md) is pinned directly in verify.py.

After replacing results, revisit the abstract, conclusion and limitations. The prospective tests follow the research plan. No result here supports robust long-distance generation, the superiority of any hierarchy, a general gain from iteration, a matched cost advantage, scaling or a comparison against a larger external model. Keep confirmation data sealed until protocol lock and defer submission pending matched confirmation, independent long-range evidence and transfer replication.

The appendix now includes a concentration bound for repeated linear reads. Its numerical example uses the architecture at the final block of a hypothetical 524,288-position input. It uses no measured performance at that width. The [exact reference and FP32 checks](../../experiments/icml2027/read_envelope/README.md) include a paired-softmax calculation and a comparison with the implementation. The claim concerns one fixed prefix in exact arithmetic. The full reader can also use exact attention and signed corrections.
