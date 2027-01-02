# LaLand-V2 · ICML 2027 evidence log

[Latest verified screens](LATEST.md) · [Protocol](../../PLAN.md) · [Legacy training results](../hl-block200/README.md)

## 2026-12-29 06:21 UTC

The existing B pilot is training at 16K on eight H100s. The research branch starts at a verified snapshot of the pilot code. The original dataset audit used the first packed worker. All 111 release manifests match the recorded inventory. The retuned worker has a different source digest, as recorded in the step-1,024 receipt.

Pinned matched A and B step 128 plus B step 4,736 before normal checkpoint pruning. The three payload digests matched their receipts. No new architecture, retrieval, validation or scaling claims are implied. The development objective and routing interventions come first. Confirmation and test remain sealed.

## 2026-12-29 06:42 UTC

The latest verified pilot export covers [A through update 128](pilot/A.json) and [B through update 5,504](pilot/B.json). B processed 2,885,681,152 positions. Its four-domain masked development CE was 6.6308 and block-start NLL was 4.9521. The latter samples one token per block. Full suffix evaluation is separate. The original worker continues under its existing stage gate.

The [first frozen development intervention](phase-a/README.md) found a 0.1258-nat advantage for forced correct over forced wrong evidence on CPU. Exact generation and learned retrieval still require measurement. The matched GPU diagnostics are queued. The six [objective comparisons](../../experiments/icml2027/README.md) are specified before observing their results.

The [architecture](../../experiments/icml2027/architecture/README.md) includes diagonal gates, sparse corrections, indexed routing, local and persistent state refinements, and independent hierarchy and token-decoder controls. The integrated CPU suite passed 71 checks. New hardware profiles and long-range evidence remain pending.

## 2026-12-29 06:47 UTC

The [training-only semantic audit](../../experiments/icml2027/training/audits/nex-10b-bindings.json) verified 111 payload digests and 1,319,104 annotated answers across the ten-billion-position curriculum. These include 527,648 span, 329,776 two-hop, 197,856 update and 263,824 arithmetic cases. This establishes data alignment. It says nothing about model accuracy.

The integrated research training and evaluation suite passed 91 CPU tests. The [linked development panel](../../experiments/icml2027/evaluation/README.md) contains 512 fresh answer instances. Training uses evidence IDs only in auxiliary losses. A pinned, detached teacher is required for latent denoising. GPU qualification remains pending on these new paths. The original pilot passed step 6,000 in its first stage.

## 2026-12-29 06:53 UTC

The [B-4,736 H100 replay](phase-a/README.md#first-h100-replay) confirms that a correct page helps loss but fails to recover an exact answer in 80 trials. Only one of the 80 live selections found the target. The current decision is to measure the six objective screens before architecture selection. No long-context promotion is authorized.

The [packed path](../../experiments/icml2027/architecture/PROFILE.md) reuses gain features and BF16 vocabulary casts with FP32 gradient accumulation. [Long-context capacity](../../experiments/icml2027/evaluation/LONG_CONTEXT.md) supports a controlled constructed panel at the metadata level. Natural-document coverage above 262K is insufficient for the intended independent panel. The integrated CPU suite including execution telemetry and [statistical review](../../experiments/icml2027/evaluation/DECISIONS.md) passed 126 tests. No sealed cases were opened.

## 2026-12-29 07:09 UTC

The [paired GPU comparison](phase-a/README.md#matched-ab-replay-and-later-b) and [serial causal evaluation](phase-a/README.md#causal-language-prediction-and-512-fresh-linked-answers) are complete. B at update 128 reduces causal NLL by 0.1476 versus A at the same update, yet neither recovers a fresh answer. B at update 4,736 has 16K causal NLL 5.2223 versus 5.1979 with the shorter 4K prefix. It recovered 0/512 linked answers, including when forced to read the evidence.

The [synthetic check](phase-a/README.md#synthetic-training-check) isolated a second bottleneck. Direct evidence supervision found all 128 pages on an easy artificial task but generated only six exact answers. Two tied state updates yielded the same six-answer count. Test a learned pointer on the same two retrieved pages as a repair within the existing screening cap. No additional retrieval pass or annotation at inference is permitted.

All 32 V2 H100s are occupied by the original pilot and three objective screens. The first fully normalized worker passed two restore checks and sustained 416,770 median positions per second over 100 measured updates. Its memory and activity will be reported separately with the full run. The [benchmark source inventory](../../experiments/icml2027/benchmarks/README.md) pins 20 suites. Zero benchmark cases have been released.

## 2026-12-29 07:20 UTC

Three completed objective screens each processed 268,435,456 positions. The original relative weights gave masked development CE 7.4653. Enabling both normalizations at 1% gave 7.4823. Answer normalization alone gave 7.6126. All three recovered zero of 40 answers. Decisions await all six screens and matched causal scoring. The 16K pilot continues unchanged.

A [new synthetic control](phase-a/README.md#sensitivity-to-page-choice-and-token-position) separates selecting a correct page from copying its contents. Position shifts reduced exact recovery even with high page recall. The [numerical audit](../../experiments/icml2027/numerics/README.md) found a sign error under adversarial positive-memory subtraction. The [streamed decoder](../../experiments/icml2027/architecture/PROFILE.md) and [five controls](../../experiments/icml2027/controls/REMATERIALIZATION.md) now drop unnecessary checkpoint references. All 259 CPU tests passed. The memory and gradient checks use tiny fixtures. H100 qualification is pending for these paths.

## 2026-12-29 07:29 UTC

The [anonymous working draft](../../paper/icml2027/main.pdf) reports development and synthetic measurements. The [source and verifier](../../paper/icml2027/README.md) check 12 input records, six tables, 26 rows and eight citation keys. The official review template compiled to eight pages including references and the appendix. No conference submission has been made.

The [training-only binding audit](../../experiments/icml2027/architecture/BINDING.md) sampled 49,152 linked queries. Most span answers used four distinct tokens, unlike the initial repetitive toy task. A second synthetic test recovered 128/128 answers with the correct page first and 1/128 with the same two pages reversed. Page order and position are now explicit concerns for the reader. This synthetic result provides no evidence of a production recall gain.

## 2026-12-29 07:38 UTC

The [38-arm register](../../experiments/icml2027/campaign/README.md) assigns every development slot, including the matched causal controls, before choosing an objective or a routing anchor. Four completed objective runs each used 268,435,456 positions. All had zero net recovery. Answer normalization alone exceeded the 2% short CE limit in at least one domain. Across the four synchronized 100-update profiles, mean GPU activity ranged from 98.46% to 98.53% and mean board memory was 73.81 GiB per H100. The 5% and 10% linked-loss arms are still running.

The [lexical simulation](../../experiments/icml2027/architecture/LEXICAL.md) only used training rows. A generic recency weight put the span answer first in 1,197 of 1,234 cases. Both pages were recovered in just 7 of 766 related queries. In [separate synthetic cases](../../experiments/icml2027/architecture/RANK.md), rewriting source positions erased the lexical recovery advantage even with the correct page ranked first. Raw cases, locked data and model weights are excluded from this record.

## 2026-12-29 07:44 UTC

The [lexical router](../../experiments/icml2027/architecture/LEXICAL.md) passed scalar-reference and prefix checks. A synthetic CPU index replay produced identical candidates across two chunk sizes over 524,288 positions. This validates index bookkeeping only. A model must still demonstrate recall and language gains with long training. The [matched route observer](../../experiments/icml2027/evaluation/ROUTE_AUDIT.md) will report page selection, rank, forced reads and location shifts at frozen weights.

All 32 follow-up model configurations now pass the shape and parameter checks with an indexed anchor. Their range is 199,635,840 to 200,480,385 unique parameters. The [hardware estimates](../../experiments/icml2027/costing/README.md) set initial packed policies. A [sampled subtraction audit](../../experiments/icml2027/numerics/README.md#instrumented-subtraction-check) accompanies the second update. A total of 347 integrated CPU checks passed before the last benchmark-adapter update, followed by 41 passing adapter and registry checks. No locked cases were scored.

## 2026-12-29 07:49 UTC

All [six objective screens](objective/README.md) finished on 8 H100s each, consuming 10.289 scheduler H100-hours for 1,610,612,736 positions across runs. The 5% normalized recipe ranked first among four eligible recipes. All six recovered zero exact answers in 40 trials. Against a0r0 the selected recipe reduced linked first-token NLL by 0.0335 nats, with the paired interval spanning zero. Text block-start NLL increased by 0.0379 nats [0.0143, 0.0608]. This is a diagnostic choice with a measurable text tradeoff.

The [19 initial component and control recipes](objective/components.json) are bound to the selection digest. The single-key rank was fixed before serial scoring. We queued the independent causal evaluation and the first matched pair on the same seed, with evidence supervision alone versus evidence supervision and a pointer. No architecture has been promoted. The additional [long-stage cost study](../../experiments/icml2027/costing/README.md) uses synthetic shape estimates. The combined CPU run passed 371 checks.

## 2026-12-29 08:02 UTC

The [original pilot reached its 16K boundary](phase-a/README.md#end-of-the-original-16k-curriculum) and remains held. It finished 4,631,290,880 positions. We verified the endpoint digest, gate, two independent scoring paths and 30 minutes of device telemetry. Ordinary causal prediction improved since step 4,736. At step 8,834 a 16K prefix raised NLL by 0.0340 compared with 4K on the same suffixes. Both retrieval gates failed. No longer stage was launched.

The [serial comparison of all six objectives](objective/README.md#independent-causal-scores) found lower live answer loss at the selected 5% recipe (−0.4040 nats per token against a0r0). All six had zero exact answers, even with supplied pages. These results cover development only. The independent causal scorer and synthetic content reader tests passed. The bounded routing comparison is in progress.

## 2026-12-29 08:14 UTC

The [matched 16K component screens](screens/README.md) each used 268,435,456 positions. Adding a pointer to the exhaustive evidence model lowered causal text NLL by 0.1479 [0.1063, 0.1960] and linked NLL by 0.2798 [0.1666, 0.3660]. Neither model generated any complete linked answers. Both eight-card workers sustained over 416,000 positions per second. The [independent matrix accounting](screens/matrix-audit.json) matched both sampled updates. Recomputing activations accounted for 13.3% of the traced matrix work. Matrix work per second is an estimate. GPU activity and memory readings come from device telemetry.

The [lexical run](screens/s17-lexical-s42.json) found every required page on 359/512 development questions. It generated 122/128 spans and 113/128 updates exactly. Neither math nor related queries had a correct full answer. The mechanisms differ. Math had all pages on 114 queries while related had none. Both arithmetic execution and multi-hop retrieval remain open.

The separate single-key check went from 2/40 at step 128 to 11/40 at the hour checkpoint and 4/40 at 512, despite 40/40 page hits at all three points. Net English recovery fell to 1/20 at step 512. This fails the two-answer threshold. No stage was advanced. The indexed comparison, paired page interventions and [frozen-reader check](../../experiments/icml2027/content_reader/DEVELOPMENT.md) remain separate. The [confirmation reader](../../experiments/icml2027/confirmation/README.md) has only seen synthetic fixtures.

## 2026-12-29 08:24 UTC

The [indexed router](screens/s14-index-s42.json) completed the same exposure as the pointer and lexical runs. It found every required page for 5/512 questions and answered none exactly. All three met the short-text and hardware criteria for screening. The [registered decision](screens/anchor.json) chose the lexical router for the [13 state and decoder comparisons](screens/recurrent.json). Its 16K causal NLL was 7.0744 versus 7.2916 with the learned index and 7.4289 with exhaustive evidence supervision. This comparison changes supervision too. All three still had a higher NLL at 16K than at 4K, and none cleared the full bilingual gate.

We checked 512-step report receipts against the four training payloads, the release and the ordered input inventory. The [long-context audit](../../experiments/icml2027/long_audit/README.md) also detected a dense-control profiling failure under rectangular attention and dense gradient allocation on archive reads. It uses isolated CPU examples. The [two-hop selector](../../experiments/icml2027/bridge_probe/README.md) is an independent synthetic probe. Its successes and its failures on distractors are outside the registered screens. The longer-training and confirmation gates remain closed.

The [finalist worker](../../experiments/icml2027/finalist_worker/README.md) verifies the approved checkpoint identities, recomputes the 16K development panel and profiles serving with one active rank. The CPU suite passed 140 targeted checks. Hardware profiling of finalists awaits the completed screen roster and cost matching.

## 2026-12-29 08:38 UTC

The [forget-only gate](screens/s09-forget-s42.json) increased 16K causal loss by 0.1854 nats per token [0.1479, 0.2262] against the additive pointer at equal exposure. Both had zero exact answers. The first two-round local state screen is queued on the selected lexical route. We also queued the paired route interventions. The other two eight-card requests in this shared group belong to separate work and remain untouched.

The [training-only two-hop replay](../../experiments/icml2027/bridge_probe/TRAINING.md) measured 49,152 linked queries from three training packets. Related-key coverage rose from 15/12,256 to 11,190/12,256. Span coverage fell from 19,067/19,744 to 8,023/19,744. Simple replacement reduced overall complete coverage by 373 cases. These are page hits, with no network generation. The [sparse backward experiments](../../experiments/icml2027/long_audit/SPARSE_BACKWARD.md) reduced cumulative tensor allocations in a 128-cut synthetic stress case and cost more on some small workloads. The 110 combined replay, synthetic and archive tests passed on CPU.

The [anonymous draft](../../paper/icml2027/main.pdf) now includes the pilot endpoint, normalization experiments and routing comparison. A source verifier checks 21 input records, seven tables and eight citations. The eight-page build includes references and an appendix. We have made no submission or benchmark release.

## 2026-12-29 09:10 UTC

The [post hoc H100 route replay](screens/CONDITIONAL.md) is complete. S17 recovered 235/512 linked answers live, 220/512 with the labeled pages and 0/512 with its copy head disabled. Supplying the evidence lowered answer loss even though exact recovery fell. Moving the single-key evidence a few tokens inside its page preserved all 40 first-place hits and left zero exact answers. The first priority is to measure use of page contents and position sensitivity.

A [protected two-hop search](../../experiments/icml2027/bridge_probe/CONDITIONAL.md) lifted training-packet coverage from 34,952/49,152 to 45,833/49,152. On development, complete coverage rose from 359/512 to 478/512. The 119 gains all came from related keys. The selection comparison does not establish an answer gain or a throughput claim. S17 stays the preregistered recurrent baseline.

The [teacher preflight](screens/preflight.json) verified all 32 non-objective recipes, including the real frozen checkpoint on synthetic inputs. An independent device check caught a [CPU projection in the latent arms](../../experiments/icml2027/ops/LATENT.md) before submission. We added a separate placement entry point and checked the unchanged synthetic CPU gradients. S21 and the content intervention are queued, with 16 cards committed to these two jobs and another 16 counted toward the shared ceiling. Hardware qualification, [context checks](../../experiments/icml2027/context_dev/README.md) and the [eight-round extrapolation](../../experiments/icml2027/configs/score-r8.json) require independent readback. No additional training length or confirmation access has been authorized.

## 2026-12-29 09:24 UTC

The first two-round local state screen is training. Its [pinned step-128 comparison](screens/early-21-17.json) with the lexical baseline covers 67,108,864 positions at seed 42. S21 reduced 16K causal loss from 7.4902 to 7.1900. The difference was −0.3002 [−0.3268, −0.2708] nats per token, with lower loss in every domain. The shorter 4K comparison also improved by 0.2877. The 16K penalty shrank by 0.0125 [0.0051, 0.0190], but remained positive for both systems. S21 recovered 0/512 linked answers against 1/512. These early scores provide no basis for promotion.

Independent telemetry for 100 measured updates after 20 warmups showed 410,460 positions/s, 98.37% GPU activity and 72.14 GiB per board (90.57%). This is 2.7% less throughput than S17. Activity describes busy time. The state-loop study still requires matched cost and exposure, independent seeds and retrieval evidence. We checked the [full-width latent student gradients](../../experiments/icml2027/ops/LATENT.md) on artificial CPU rows, with zero optimizer updates.

The [benchmark review](../../experiments/icml2027/benchmark_review/README.md) checks nominated systems, complete length panels and clustered uncertainty before public reporting. Synthetic tests passed. No confirmation, benchmark or test cases were opened. The [working draft](../../paper/icml2027/main.pdf) now includes the frozen-page and position interventions, with eight tables verified from 23 source records. The main body ends on page six. References and appendices bring the draft to nine pages.

## 2026-12-29 09:39 UTC

The [first tied-state comparison](screens/STATE.md) completed 512 updates on eight H100s and passed checkpoint readback. At equal exposure S21 reached 7.0249 causal NLL and 242/512 complete answers. S17 reached 7.0744 and 235/512. At the first trainer-clock crossing, S21 recovered 139/512 compared with 199/512 for S17. Both always found 359 complete evidence sets on this panel. The short versus long context contrast remains inconclusive. S21 meets the early region and single-key counts. S22, the persistent state comparison, and the content diagnostic are queued. Twelve of 38 screens are complete.

The [separate CPU BF16 generation replay](screens/CONDITIONAL.md#independent-cpu-bf16-generation) found that protected search added 119 complete sets and lost 25 exact answers. All 25 had retained the correct span in first place. We hold the original lexical route fixed. The [model audit](../../experiments/icml2027/mechanism_audit/README.md) reproduced its complete synthetic receipt byte for byte. It also identified a prefill RNG sensitivity in the persistent latent arm. A [paired sensitivity replay](../../experiments/icml2027/seed_dev/README.md) is prepared for S24. Its historical evaluation will remain intact.

The [65K continuation worker](../../experiments/icml2027/long_training/README.md) checks the 8,834 parent, pauses after 120 measured and warmup updates and holds at update 10,882. Its 42 CPU checks passed, including two-rank replay and latent target placement. No screen or prior pilot is being continued to 65K. The [draft](../../paper/icml2027/main.pdf) now includes the first state comparison, training cost caveats and reproducible figure. No confirmation or external benchmark cases were read.

## 2026-12-29 09:54 UTC

An [independent address audit](../../experiments/icml2027/chain_transfer/README.md) reproduced 12,505/16,384 whole answers on an additional training packet, compared with 8,293 from the first page and 6,484 from the pair. The fitted selector helped resolve distracting companions. Arithmetic stayed at zero. This measures ID addressing on constructed streams. Effects on language loss and generated answers require separate paired development evaluation.

The [vocabulary projection prototype](../../experiments/icml2027/vocab_probe/README.md) retained nearly twice as many score chunks on CPU within the modeled payload. The projected displacement of sampled matrix work is only 1.52% for S17 and 1.17% for S21. End-to-end speed and peak H100 memory remain unmeasured for this change. Existing trainer releases are unchanged.

## 2026-12-29 10:02 UTC

The [frozen content intervention](screens/CONTENT.md) completed on eight H100s across S08, S14 and S17. S17 recovered 36/40 original single-key answers versus 4/40, then 0/40 after moving the query one token earlier. Linked updates dropped from 113 to 29 of 128. Its learned copy reader remains the control. The independent CPU [companion ablations](../../experiments/icml2027/pair_pointer/README.md) expose a separate tradeoff between shared text and near-duplicate keys.

S22 finished its 100 measured updates at 411,112 positions/s with 98.27% sampled activity and 90.53% board memory use. S23 was submitted when the intervention released eight cards. The [131K development review](../../experiments/icml2027/long_dev131/README.md) and [ordered training continuation](../../experiments/icml2027/staged_training/README.md) passed an integrated suite of 65 synthetic CPU checks with the 65K worker. No model qualified for longer training through these code tests.

## 2026-12-29 10:08 UTC

The [prefix selector on development documents](../../experiments/icml2027/chain_dev/README.md) addressed 363/512 complete answers compared with 223/512 from the first page alone and 237/512 from both. It recovered the IDs for 119/128 related questions and 0/128 arithmetic questions. The [synthetic abstention audit](../../experiments/icml2027/selective_copy/README.md) found failures on unfamiliar templates and contradictory labels with identical local observations. A separate paired generation run and ordinary-text interference check are in progress. Neither is part of model selection.

At the first trainer-hour crossings, S22, S21 and S17 had 16K causal NLL of 7.1774, 7.1943 and 7.2427, respectively. Their complete linked answers were 143, 139 and 199 out of 512 at updates 259, 264 and 273. At equal update 256 the lowest loss was S21's 7.1673. The S22 endpoint is pending.

## 2026-12-29 10:19 UTC

The [persistent state screen](screens/STATE.md#what-changes-with-a-persistent-carry) finished 512 updates with 7.0363 causal NLL and 245/512 exact linked answers. Relative to local refinement, NLL worsened by 0.0114 nats [0.0039, 0.0188]. The three-answer advantage has a paired interval including zero. S22 recovered 4/20 English and 5/20 Chinese single-key trials net of removals. No new stage was authorized. S23 passed replay and its synchronized profile at 348,682 positions/s, 72.51 GiB/card, 99.09% sampled GPU activity and 91.04% sampled board memory. Its update-128 causal NLL was 7.2883.

The revised [draft](../../paper/icml2027/main.pdf) labels initial top predictions separately from whole-answer generation. It now includes the CPU protected-search losses, hardware reader replacement, carry comparison, earlier-answer conditioning and limitations of three-seed inference. The checker verified 29 input records and 34 measured table rows. The body ends on page seven. No submission has been made.

The [Phase D parent proposal](../../experiments/icml2027/phase_d_parent/README.md) and [independent distant-recall review](../../experiments/icml2027/claim_audit/README.md) passed six and 106 focused synthetic checks respectively. One unresolved constraint blocks confirmation with the development trainer. Its row seed is the run seed plus 64 times the update plus the row index. Consecutive seeds would share 31 of the 32 mask seeds per 16K update, and its physical example order would remain identical. Fresh pair-specific orders and independent training randomness need to be bound to the confirmation receipts before those runs can start. This does not change the paired seed-42 screen releases. No locked targets were opened.

## 2026-12-29 10:28 UTC

The [fresh order prototype](../../experiments/icml2027/confirmation_schedule/README.md) replayed all 329,776 physical row addresses per 10B run without reading text. Seeds 42 and 43 previously shared 317,998 corruption keys. They now share zero. The new orders preserve all original batch memberships and keep candidate and control rows aligned within a pair. Training-side integration and H100 qualification remain open. Existing development reports retain their original RNG and physical order.

The [cost audit](../../experiments/icml2027/resource_audit/README.md) found a 6 MiB index snapshot per row on each immutable append and repeated vocabulary conversions during generation. Its byte projections count tensor outputs. They provide no measured accelerator speedup. The [synthetic layout stress test](../../experiments/icml2027/layout_transfer/README.md) fixes 5,040 prefix-only prompts across 16 families before the trained selector replay. Its primary comparison uses the frozen selector against both protected pages. The panel excludes training, development examples and sealed records. All 64 focused CPU checks passed across these three packages.

## 2026-12-29 10:34 UTC

Fourteen of 38 screens now have verified endpoints. [Latent local refinement](screens/STATE.md#local-state-with-latent-denoising) scored 7.0571 causal NLL versus 7.0249 for deterministic refinement, at lower throughput. S31 is testing a single state update and S24 is queued for latent refinement with carry. The shared cap includes both projects' commitments.

The [H100 protected-search replay](screens/CONDITIONAL.md#h100-protected-search-replay) verified a loss of 26 complete answers despite 119 additional complete page sets. The [selector stress test](../../experiments/icml2027/layout_diagnosis/README.md) independently found that a binary order feature switches all 720 synthetic indirect addresses between correct and incorrect. A strong distractor elicited unsupported four-ID commitments in 720/720 missing-record cases. The selector is experimental and remains outside the training recipes. The confirmation and test splits remain sealed.

## 2026-12-29 10:41 UTC

The [development shortlist rule](../../experiments/icml2027/nomination/README.md) is recorded after 14 of 38 screens and before any continuation. The private preview still requires 24 outcomes. It fixes the future clock threshold using measured training costs and teacher preparation before observing continuation quality. Twenty-six CPU tests covered ranking, incomplete rosters, altered evidence, time alignment and retention.

Both [immutable lexical index variants](../../experiments/icml2027/lexical_cow/README.md) reproduced every ranked candidate on a synthetic trace of 524,288 positions. The striped design lowered cumulative snapshot bytes from 96 to 3.208 GiB. The full-table alternative had worse tail latency in the isolated CPU test. The 20 focused tests passed in integration. This is an index replay. We have no evidence here of trained 524K language or retrieval ability. The original implementation remains in the registered jobs.

## 2026-12-29 10:43 UTC

[Refitting the support selector without relative page order](../../experiments/icml2027/order_ablation/README.md) increased synthetic indirect recovery from 360/720 to 720/720. It lost five updated answers on a separate 16,384-query training packet. Strong rivals without evidence still induced 720/720 unsupported four-ID commitments. Two runs agreed byte for byte. No trained language checkpoint changed.

The [source audit](../../experiments/icml2027/source_audit/README.md) checks ordered document fragments, permitted paired reuse, exclusions and unresolved provenance. Together the audit and selector refit passed 69 integrated CPU checks. The synthetic audit cannot attest disjointness of real benchmark or confirmation sources. No such cases have been inspected.

## 2026-12-29 10:49 UTC

[S31 and S21](screens/STATE.md#what-does-the-second-tied-update-contribute) share 200,198,305 parameters. Two updates reduced 16K causal NLL by 0.0389 [0.0293, 0.0481] nats versus one after the same 268,435,456 positions. Exact linked answers were 242 versus 243. Neither model shows a demonstrated benefit specific to the extra context. S31 is the fifteenth completed screen. S25 has started with an autoregressive H/L decoder.

The new [confirmation training runtime](../../experiments/icml2027/confirmation_training/README.md) passed 13 integration tests. Its synthetic trajectory covered 11,778 updates, externally bound profiles, clean restart and development stops. Fresh seeds bind the physical training order and independent row keys. This is a CPU implementation result. No confirmation job has been admitted and the panels remain sealed.

## 2026-12-29 10:58 UTC

Sixteen of 38 screens are complete. [S24](screens/STATE.md#do-latent-updates-help-a-persistent-state) gave 7.0380 causal NLL and 229/512 exact answers. Deterministic local refinement leads this four-way comparison on text loss, while persistent deterministic refinement leads on exact answers. The [initialization reconstruction](../../experiments/icml2027/initial_weights/README.md) agreed across two full-scale CPU runs. The [cost export](screens/state-clocks.json) separates pre-save, exit and scheduler hours, including the teacher charge where applicable. The paired context intervention has started.

[Prepared BF16 weights](../../experiments/icml2027/prepared_inference/README.md) matched the native CPU test outputs, including all 496,140 logits in a separate full-vocabulary projection. Full preparation had higher cold-start cost than output-only caching on three of four synthetic generation cells. The [copy veto](../../experiments/icml2027/evidence_guard/README.md) eliminated the 720 observed false commitments on the original missing-rival layout, yet accepted 266/384 fresh missing near keys and 384/384 missing links. Neither experimental change is enabled in training.

## 2026-12-29 11:10 UTC

The [autoregressive decoder comparison](screens/DECODER.md) brings the screen count to 17/38. S25 reduced causal NLL by 1.53% at equal positions and trained 13.0% more slowly than S17. The [prefix-order intervention](screens/CONTEXT.md) found no clear advantage from the original order in any of five masked-block models. On the distant constructed queries S22 recovered nine net answers out of 32. The refreshed [anonymous manuscript](../../paper/icml2027/main.pdf) covers the earlier matched-depth and latent results. All nine tables passed the evidence verifier.

The [reviewed operations path](../../experiments/icml2027/confirmation_ops/README.md) and [synthetic NCCL qualification](../../experiments/icml2027/confirmation_qualify/README.md) passed 40 focused CPU checks. Hardware proof remains pending. No confirmation or test panel was opened.

## 2026-12-29 11:18 UTC

The [joint archive-gradient experiment](../../experiments/icml2027/joint_adjoint/README.md) reproduced native forward and backward results in isolation and on eight small CPU model replays. At 128 cuts within 4,096 positions it reduced cumulative CPU-visible backward allocations from 502.31 to 22.36 MiB. The number of retained references rose from 1,344 to 14,208. These are operator measurements. GPU savings and full-length training behavior remain unknown.

An adversarial opposed-key input exposed FP32 mass error of 0.000627 in additive corrected memory despite zero coordinate flags. The mixed read remained within 0.00000012 of the FP64 reference in that case. Both native and grouped paths reproduced this issue. No change to live training was made.

All 1,364 integrated CPU tests at commit `74f5866` passed. The new operator package and the [additional context groups](../../experiments/icml2027/context_ops/README.md) separately passed 27 and 17 checks. The five diagnostic groups cover the 27 remaining architecture endpoints once their original screens complete. The additional groups are outside the nomination rule.

## 2026-12-29 11:28 UTC

Eighteen of 38 screens are complete. The [four-way H/L comparison](screens/DECODER.md#does-the-loop-depend-on-how-tokens-are-decoded) found a 0.0380-nat difference between loop effects by decoder. S26 scored 6.9548 causal NLL and 236/512 exact answers. S27 and S28 are training the matched flat alternatives.

The [eight-H100 synthetic restart](qualification/README.md) passed offline replay. The [transfer feasibility review](../../experiments/icml2027/transfer_readiness/README.md) shows all 207 possible pairings meet the size rule but highlights a projected compute shortfall. The [distance audit](../../experiments/icml2027/distance_review/README.md) found no genuinely remote replacement at the current maximum context. These three new CPU suites for architecture contrasts, transfer and distance passed 21, 49 and 33 checks. Sealed panels remain untouched.

## 2026-12-29 11:39 UTC

Nineteen of 38 screens have completed. The [first flat comparison](screens/STACK.md) lowered 16K text loss by 1.39%, recovered seven more net single keys and lost 18 linked answers. Its steady training rate was within 1% of S17. The two logs attribute 168.35 of 171.98 additional elapsed seconds to validation windows. S28 is training with a loop. S29 is the flat AR comparison.

The [timing audit](../../experiments/icml2027/timing_dev/README.md), [batched scorer](../../experiments/icml2027/packed_suffix/README.md), [local numerical repair](../../experiments/icml2027/suffix_replay/README.md) and [short benchmark reviewer](../../experiments/icml2027/short_review/README.md) passed 13, 36, 32 and 35 CPU checks. The suffix repair only corrects errors on covered pages. Its synthetic fallback fraction reached 99.94% for one 524K lexical workload. It remains off. The benchmark checks used generated inputs. No external score or confirmation claim is available.

## 2026-12-29 11:44 UTC

[Twenty of 38 screens](LATEST.md) have verified endpoints. S26 leads on text loss, S22 on linked answers and S27/S28 on net single-key recovery at equal positions. The [flat loop](screens/STACK.md#does-the-flat-stack-benefit-from-a-loop) improved text loss by 0.12% over the flat single-pass model. Their net single-key counts were equal. Across the six objective and 14 architecture screens, the scheduler charged 39.57 H100-hours. The current and queued jobs, earlier pilot and extra diagnostics are accounted for separately. No finalist decision has been made.

## 2026-12-29 11:48 UTC

The [suffix timing protocol](../../experiments/icml2027/suffix_profile/README.md) is ready for a development-only hardware comparison of S17, S21, S27 and S28. It uses 256 natural documents at 4K and 16K. All four checkpoint identities and the observer implementation matched independent commitments. The packed scorer, observer and admission suites passed 36, 37 and 20 CPU checks. All reported model results still use serial evaluation. The separate synthetic memory qualification is queued.

## 2026-12-29 11:57 UTC

The [65K operator report](qualification/MEMORY.md) records all 33 checks and eight failures. A high-contrast correction failure escaped the warning counter. Grouped K/V preserved bitwise parity while increasing operator time by 1.49–3.53×. The earlier standalone long-context test remains on hold.

## 2026-12-29 11:59 UTC

[21 of 38 screens](LATEST.md) have verified endpoints. The [flat autoregressive model](screens/STACK.md#what-changes-with-a-flat-autoregressive-decoder) reached the lowest observed 16K text NLL at 6.6824. Its 4K NLL was lower still. Its net single-key count was zero in English and seven in Chinese. The completed screens used 41.87 H100-hours. The four-round state and flat autoregressive loop runs are in progress.

## 2026-12-29 12:01 UTC

The [working paper](../../paper/icml2027/main.pdf) now covers the four hierarchical decoder variants and five prefix interventions. The manuscript check reconstructed 49 rows in 11 tables from 48 unique records, and the decoder audit matched 147 point estimates and 84 simple intervals. The anonymous build has seven pages of main text. The full architecture comparison is still pending.

The [synthetic transfer profiler](../../experiments/icml2027/transfer_qualify/README.md) and [independent transfer reviewer](../../experiments/icml2027/transfer_training/README.md) passed 67 CPU tests together. The tests include miniature paired histories with restart and deliberately invalid receipts. No 1B calibration or transfer training has been authorized. Transfer requires the reviewed 200M results and four measured execution paths within the remaining budget.

## 2026-12-29 12:06 UTC

The [checkpoint forecast](../../experiments/icml2027/retention_review/README.md) was reproduced byte for byte and passed 20 tests. The four-finalist scenario through 200M confirmation fits the current planning envelope. Retaining the additional 1B pair requires more space under the present quota. Existing checkpoints remain in place. No training beyond the screen phase has been authorized.

## 2026-12-29 12:17 UTC

[23 of 38 screens](LATEST.md) have verified endpoints and cost 46.16 H100-hours. In all [eight architecture cells](screens/FACTORIAL.md), the loop improved text prediction within each matched pair. S30 reached 6.6271 NLL and recovered zero net English keys. [Four trained rounds and eight inference rounds](screens/STATE.md#how-deep-should-the-local-state-update-be) provided no advantage over S21's two rounds.

The [restart audit and fix](../../experiments/icml2027/dispatch_guard/README.md) covers an admission that briefly brought queued and active commitments to 40 when a peer was omitted from the filtered inventory. The evaluation started after the older trainer exited. The revised admission suite passed 96 CPU tests across shared dispatch, screening, context evaluation and confirmation. Scheduler access subsequently required renewed sign-in. S33 was running at the last successful inventory read.

## 2026-12-29 12:20 UTC

The [extra ID reader on S17](screens/SELECTOR.md) improved linked exact answers from 235 to 363 out of 512, with 119 gains in eight related-record documents. The natural-text penalty was +0.00784 at 4K and +0.00620 at 16K. Strict abstention kept the indirect gains but refused all single-key proposals. The separate reader does not qualify for the single-lookup ranking.

The [archive follow-up](qualification/MEMORY.md#cpu-follow-up) and [selector audit](../../experiments/icml2027/selector_stability/README.md) passed 72 CPU checks together. The native archive path stays in use.

## 2026-12-29 12:22 UTC

The [transfer operations adapter](../../experiments/icml2027/transfer_ops/README.md) passed 38 synthetic CPU checks in integration, including four calibration receipts, live and queued peer commitments, missing restart states, permission and spend checks, and a miniature pause and resume. Dry admission is the default. No actual calibration or transfer request was sent. The evidence, capacity and storage constraints remain in force.

## 2026-12-29 12:27 UTC

S33 reached 512 updates, 268,435,456 positions and a successful local worker exit. The checkpoint matched the sidecar and the latest pointer at `613ee5623767c97e069cf82c50e4b2263f80dca1e1d60b13a12f32c6cfe91c75`. The provisional 16K NLL was 7.06706, with 232/512 linked answers and 1/20 English and 4/20 Chinese net keys. S21 had 7.02494 and 242/512. The untied model reached 411,347 positions/s in qualification. Across updates 21–120 the sampler measured 98.50% GPU activity and 72.14 GiB per card (90.58%). The trainer recorded 1.9256 H100-hours. Scheduler reconciliation remains pending. This provisional result is excluded from the dashboard, nomination and billed totals.

The [anonymous working draft](../../paper/icml2027/main.pdf) now reports all eight architecture outcomes and the 65K operator failures. The source checks recovered 57 rows in 12 tables from 63 distinct aggregate records. All 37 decoder and stack manuscript tests passed. The PDF has eight pages through the impact statement and 13 pages including the appendix. The integrated CPU suite passed 1,843 checks. A further 38 transfer operations tests passed separately. No confirmation, transfer or external benchmark scores are claimed.

## 2026-12-29 12:58 UTC

The [CPU checkpoint rehearsal](../../experiments/icml2027/retention_review/README.md#optimizer-rehearsal) matched the published hashes and verified the AdamW cursors of all 17 scheduler-closed architecture screens. The [continuation intake](../../experiments/icml2027/phase_c_intake/README.md) now verifies each retained checkpoint before admission and commits its sidecar in terminal evidence. No shortlist or continuation was approved.

A [synthetic restart conflict](../../experiments/icml2027/dispatch_guard/README.md#conflicting-observations) showed that a cached completion could overwrite a live commitment in the scheduler inventory. The shared controller now stops on disagreement and on incomplete or duplicate pagination. The combined scheduling checks passed 184 synthetic tests. The subsequent custody checks passed 70 tests across admission and nomination, with a separate rehearsal regression. These counts overlap. No new hardware was reserved. Scheduler access still requires restored sign-in.

## 2026-12-29 13:03 UTC

The [single-pair development comparison](../../experiments/icml2027/shared_dev/README.md) is running on CPU. It uses the same S17 weights, training-only selector and development cases as the earlier separate lookup study. Four new packets replace the interrupted pilots and add finite-logit checks on all four reveals plus a second check of 224 inactive suffix positions on eight documents per length. All 77 local synthetic checks passed. The independent reader reconstructed the initial four units of each packet. The run is incomplete. No result from this diagnostic enters the screen ranking.

## 2026-12-29 13:08 UTC

The [positive memory reference](qualification/MEMORY.md#excluding-selected-writes-without-subtraction) passed 12 synthetic tests in integration. The numerical, narrow-depth and storage files reproduced byte for byte, including the improved high-contrast results and the large storage cost. The [copy calibration design](../../experiments/icml2027/copy_calibration/DESIGN.md) fixes a training-only fit and abstention rule for the protected reader. Both studies are outside the registered training comparisons.

## 2026-12-29 17:09 UTC

The [long-term tracker](../../LONG_GOAL.md) now connects screening, confirmation, the distance test, transfer and the paper. The scheduler still requires sign-in. S33 remains provisional. There have been no further dispatches from this review.

The [finalist scoring handoff](../../experiments/icml2027/phase_c_handoff/README.md) links the exact retained cost crossings and endpoints to a reviewed score operation, scheduler bill, completion and independent rescore. Its synthetic scheduler tests include restarted peers, active exceptions and mismatched receipts. The [vocabulary qualification protocol](../../experiments/icml2027/vocab_qualify/README.md) also checks allocator limits, timing consistency and the ranks with peak-memory regressions. Neither a real finalist score nor an H100 vocabulary speed measurement is available.

Two fresh CPU fits of the [copy abstention rule](../../experiments/icml2027/copy_calibration/README.md) produced identical bytes with SHA-256 `f8763e0024d5485bcdf0057443bcc4ff008b1b1138b4a3b3e826e9354f6e1a6d`. Each fit used 22,875 complete proposals. The separate calibration packet activated copying on 2 of 3,072 ordinary documents across the two context lengths. The subsequent training audit and paired development replay are separate measurements. The paired analysis now reuses the same document draws within each stratum for every subgroup. A combined synthetic test run passed 200 checks across the copy calibration, shared reader, paired replay, scheduling, finalist intake and handoff, and vocabulary qualification packages.

## 2026-12-29 17:15 UTC

The [online positive memory reference](qualification/MEMORY.md#reusing-completed-chunk-summaries) reproduced all three deterministic reports byte for byte. The working set for summaries is smaller than the full positive tree. CPU time at 64-wide heads rose to 2.80–5.21 times the native cost. The 524K figures are analytic shapes only. The registered training path is unchanged.

The [storage reconciliation](qualification/balance-23.json) matches direct enumeration for both two- and four-finalist scenarios. The 808.75 GiB free at measurement covers the modeled checkpoint tensors through 200M confirmation. All scenarios need additional capacity for transfer. Forty integration checks passed across the positive reference and retention review. The CPU reader replay resumed from verified units after a second memory-pressure pause on its shared host. No training checkpoint was moved or deleted.

## 2026-12-29 17:22 UTC

The [fixed abstention study](screens/CALIBRATION.md) found a negative result. Of 16,384 linked queries in the separate training packet, 16,220 had complete proposals and 12,518 were fully correct. All complete proposals fell strictly below the threshold. Four of 3,072 plain documents still activated copying. A separate ID reduction changed 20 of 458,752 token choices and zero gate decisions. The calibration rank value and original training counts reproduced. The rule stays frozen for the paired development replay and is ineligible for selection.

The [long-row vocabulary prototype](../../experiments/icml2027/stream_cast/README.md) passed exact CPU comparisons through repeated optimizer updates, including a two-rank Gloo replay. Both the single-process and distributed reports reproduced exactly on separate invocations. The 41 focused tests span the prototype and copy calibration. The operator and byte estimates do not establish GPU speedup. No registered training source or allocation changed.

## 2026-12-29 17:28 UTC

The [read-only billing check](../../experiments/icml2027/expense_review/README.md) reproduced 179,672,000 GPU-milliseconds across 37 closed allocations, or 49.9089 H100-hours. All 23 published training charges matched the private records. The total includes six diagnostic or qualification jobs and eight development evaluations. S33 and the three earlier pilots remain outside that subtotal. Sixteen offline regression tests passed. Live accounting, including shared commitments, still requires scheduler access.

## 2026-12-29 17:43 UTC

The [training-only ordering diagnostic](screens/CALIBRATION.md#why-a-different-cutoff-cannot-rescue-this-score) found 56 distinct ordinary calibration documents above the best correct linked proposal on each training packet. Any nondecreasing decision on this score that retains even one correct proposal would violate the two-document budget. No correct proposal shared its exact feature vector with three or more distinct ordinary calibration documents. The failure already occurs on the original fit. The 30 copy-calibration tests passed. The gate and ranking protocol remain frozen.

## 2026-12-29 17:51 UTC

The CPU suite on `9cde17b` passed in two groups, 2,087 checks and 27 isolated checks, for 2,114 total. The subsequent [streamed update study](../../experiments/icml2027/stream_update/README.md) passed 57 focused checks, which overlap the earlier suite. Two fresh two-rank CPU runs matched on losses, gradients, weights and AdamW through two updates on each of five generated variants. A dry release verified 120 input addresses and 1,011,829,793 parameters in both 1B modes. A simulated orchestration test checked save and restore, failure cleanup and external receipt validation. No hardware measurement or admission follows. The live scheduler still requires reauthentication.

## 2026-12-29 18:12 UTC

The [training support replay](screens/CALIBRATION.md#what-the-56-high-scores-mean) verified identical membership of the 56 calibration rows that block the affine gate. Nineteen retrospective maxima correctly predicted all four slots. Across the same blocks, 102 of the 224 slots had no target support. The result shows why treating every ordinary continuation as a negative can suppress useful repeats. It does not establish that enabling this reader improves language modeling.

[Appendix D](../../paper/icml2027/main.pdf#page=12) now distinguishes the original two-reader CPU result from the ongoing shared-pair evaluation. The anonymous build has eight pages through the references and six appendix pages. The verifier checks 14 tables, 64 rows and eight citations. The [training-only protocol](../../experiments/icml2027/signature_gate/DESIGN.md) was committed before fitting either new score. The scheduler remains unavailable. No new H100 launch, nomination or change to the frozen screens was made.

## 2026-12-29 18:23 UTC

Two independent fit files and two replays separately agreed byte for byte in the [training-only comparison](screens/SIGNATURE.md). A table of repeated prefix measurements accepted 5,210 correct and five wrong proposals over 16,384 linked questions. The paired affine rule accepted none. The table activated on one of 3,072 ordinary rows and the affine rule on three. All accepted proposals used only 16 patterns. No arithmetic proposal was fully correct. The [public verifier](../../experiments/icml2027/signature_review/review.py) checks the aggregate without raw rows. These are address counts only. No screen, nomination, training allocation or sealed evaluation changed.

## 2026-12-29 18:30 UTC

The [calendar review](../../experiments/icml2027/calendar_review/README.md) reproduces the earlier production forecast and adds the four serial calibration paths. At two free nodes the 200M six-arm projection takes 83 hours at flat rates or 112 with a 10% throughput loss per doubling. The 1B projection misses both limits even at flat historical proxy rates. The optimistic streamed floor is 24,565 positions/s per node. Sixteen arithmetic checks passed. This is a planning gate only.

A third CPU replay of the [ordinary-text support diagnostic](screens/CALIBRATION.md) reproduced the second aggregate byte for byte after the documentation correction. The CPU development replays can resume from their last verified progress files after memory pauses. The scheduler still requires a fresh login.

## 2026-12-29 18:36 UTC

The [draft appendix](../../paper/icml2027/main.pdf#page=13) now reports how strongly the training-only result depends on recurring feature patterns. The paired study supplied no correct arithmetic proposals. Nine copy checks and 37 other manuscript checks passed. The renderer now includes seven source records for this section and verifies 57 additional unique records across the paper, alongside 11 pilot aggregates and a synthetic order check. The PDF still has eight pages through the references and six appendix pages. It remains an anonymous working draft. No submission was made.

## 2026-12-29 18:54 UTC

Eleven focused CPU tests and two independent distributed runs passed for [direct vocabulary gradients](../../experiments/icml2027/projection_grad/README.md). The 1,052 candidate gradients in each run covered five architectures under accumulation, rematerialization and two-rank synchronization. The full-width CPU allocation probes reproduced the exact 248,070-row temporary savings in both execution orders. No H100 qualification or training change follows from these numbers.

## 2026-12-29 18:57 UTC

Two passes through the [24 synthetic timing cases](../../experiments/icml2027/positive_tile/README.md) agree that batching lowered the cost of the positive memory reader. Median CPU time fell 28–30% relative to the preceding positive implementation, with no reduction in retained tensor storage. Native subtraction remained faster in every timed comparison. Reusing page products had no consistent incremental speed benefit. Both independent runs reproduced the same 47-case numerical results. Seventeen implementation tests and seven separate public report checks passed. No training, hardware or promotion decision changed.

## 2026-12-29 19:12 UTC

The [generated S17 derivative comparison](../../experiments/icml2027/projection_profile/README.md) passed 85 CPU tests across three packages. Two 615-file archive rehearsals agreed on the parameter inventory and all 120 input addresses. Each future GPU path requires a fresh baseline, an exact restart and a separate permit. No CUDA result is available. The scheduler still rejects session renewal. S33 remains a local endpoint only. The 14 remaining training specs and the S24 seed evaluation passed local preflight across two earlier releases with 114 and 234 files. No jobs were submitted from this check.

## 2026-12-29 19:25 UTC

[Selective repair](../../experiments/icml2027/mass_replay/README.md) matched the maximum relative mass error of the direct batched positive reader on 47 CPU fixtures. It also missed a constructed error in a value column. After a synthetic input check stopped the first attempt, two full runs compared 32 matched timing cases each. On 24 ordinary schedules the method saved 40–42% of the always-positive time while retaining the native graph for backward. It lost the time advantage when most requests triggered a repair. All 49 combined CPU tests passed. No training code, hardware gate or screen changed.

## 2026-12-29 19:34 UTC

[Cache lifetimes](../../experiments/icml2027/cache_lifetime/README.md) explain why the final footprint understates the cost of three single-pass controls. At 200M and batch eight the standard 524K full prefill retains at least 111.5625 GiB of BF16 K/V. Seven standard-library checks passed. The regenerated 160 rows have SHA-256 `2f94042bc7203c36251d5786bb79a4c7f963fd7f9269e789a40f903ff3fa1bb2`. This is static accounting. No long-context test ran and no comparison or model is promoted.

## 2026-12-29 19:45 UTC

The [revised literature review](../../paper/icml2027/PRIOR_WORK.md) records direct precedents for removing a selected contribution, adjusting the denominator, sharing the cache and reusing the selection. The [anonymous draft](../../paper/icml2027/main.pdf) now cites 16 works. The central evidence is the paired intervention on a fixed reader. Architecture priority, long-distance recall and matched-cost superiority remain unclaimed. All 46 paper checks passed, the 14 tables reconciled and the anonymous PDF rebuilt. The conclusion ends on page seven. The impact statement, disclosure and references follow.

## 2026-12-29 20:02 UTC

The integrated CPU suite on `27968d3` passed in two groups, 2,301 cases and 27 isolated cases, for 2,328 total. The [new append buffers](../../experiments/icml2027/resident_cache/README.md) then matched all 18 synthetic CPU controls twice. A separate ledger reproduced the K/V snapshot totals at all 2,352 points per implementation. The 12 new package checks passed. These are short requests with reduced dimensions. No GPU, longer context, promotion or official serving result is recorded.

## 2026-12-29 20:12 UTC

The [selected-page reuse study](../../experiments/icml2027/page_staging/README.md) reproduced all 24 short generated trajectories twice. With reuse disabled the staged control reissued the same historical reads on all 32 decoding steps of a block. Reusing the selection removed 31 of those requests with identical outputs and no saving on prompt reads. All 79 combined CPU checks passed. Every calculation above 16,384 positions was integer accounting. No hardware placement, screen, checkpoint or deployment changed.

## 2026-12-29 20:13 UTC

The [S17 prefill comparison](../../experiments/icml2027/packed_prefill/README.md) produced the same native state across 20 generated CPU prompts and precision combinations for three storage policies. A second run reproduced both receipts. The default saved 19.625 MiB of traced destination writes at 16K on the tiny BF16 model and added 128 KiB at 4K. Keeping original keys and IDs and copying values changed the latter to a 16 KiB saving. All 24 tests passed, including independently authored checks of selected pages, generation and sibling continuations. CPU copy counts support no GPU speed or quality estimate.

## 2026-12-29 20:18 UTC

The [paper appendix](../../paper/icml2027/main.pdf) now includes the numerical counterexample, all three correction modes, both CPU timing repetitions, and the measured cache and prompt tradeoffs. The [independent renderer](../../paper/icml2027/operator_records.py) reads seven additional pinned measurements. The manuscript passed 53 tests and reconciled 15 tables, 67 rows and 16 citations. The rebuilt anonymous PDF is 16 pages with the conclusion on page seven. No new hardware or trained-model result is inferred from this appendix.

## 2026-12-29 20:29 UTC

The [one-pair generation result](screens/SHARED.md) matched all 752 native scores. Across 512 linked questions, lexical S17, lexical with ID copying, protected S17 and protected with ID copying recovered 235, 244, 210 and 363. The protected route lost 25 spans without added copying. With copying it restored them and recovered 119 indirect answers. Compared with the earlier separate-search reader, every binary answer outcome matched while linked NLL rose 0.04191 nats. The fixed abstention gate accepted zero of 752. Two replays agreed byte for byte. An independent calculation reproduced 495 intervals, and ten standard-library checks passed. Ordinary-text evaluation is pending. No training, promotion or held-out measurement follows.

## 2026-12-29 20:42 UTC

The [signed-value diagnostic](../../experiments/icml2027/value_check/README.md) caught all 51 errors induced by large removed values in the fixed panel. It missed ten additional errors caused by retained values with opposite signs. Positive replay alone made 36 errors on those 72 retained-value cases. All 216 masses were exact. The two stress runs agreed byte for byte. The two timing repetitions found 4.5% and 5.0% median total CPU overhead over mass-only repair on ordinary inputs. All 38 checks passed, including independent FP64 forward and gradient comparisons. Keep this diagnostic separate from the training campaign.

## 2026-12-29 21:07 UTC

Two [local storage trials](../../experiments/icml2027/transfer_storage/README.md) found 747.33 GiB available on the research volume and 8,449.58 GiB on a second project volume. The original single-volume plan would be short by 220.80–441.05 GiB in the two four-finalist scenarios. An [optional reviewed output location](../../experiments/icml2027/transfer_ops/README.md#optional-separate-volume-for-a-new-production-pair) keeps both future 1B arms together and preserves the original shared ledger, calibration, teacher and data locations. All 54 operation tests and ten storage tests passed. A simulated controller, worker and rank agreed on all stage paths and rejected a changed marker. Neither the local measurements nor the simulation establishes worker access. No permanent marker, storage reservation, new GPU job or transfer approval was made.

## 2026-12-29 21:26 UTC

The [S17 numerical check](../../experiments/icml2027/value_sample/README.md) covered 5,120 block boundaries on eight existing development documents, including 32 empty states. The largest absolute error of a normalized value against direct FP64 exclusion was 1.676e−5. All 5,088 nonempty states had positive mass. Nine full-row queries triggered the residual mass criterion. Neither signed-value criterion fired. At the 128 repeated suffix queries, both lexical implementations chose the same pages. The protected route kept the first page and changed 17 companions. An interrupted repeat produced no aggregate. The two complete processes agreed byte for byte. All 44 package tests passed. The sample had no error above 1e−4 and cannot establish sensitivity to rare failures.

The [anonymous draft](../../paper/icml2027/main.pdf) now includes the four-cell shared retrieval and copy comparison, the signed stress cases and this frozen-reader measurement. The 18-page build passed 78 paper tests and an input-by-input reconciliation of 17 tables, 77 rows and 16 citations. Ordinary text loss for the shared reader is still pending. The earlier two-search loss is a separate measurement. No model, screen, hardware gate or promotion decision has changed.

## 2026-12-29 21:39 UTC

Two independent [Git manifest replays](qualification/source-replay.json) matched the seven recorded launch releases covering 38 attempts. All 32 available direct report receipts, including the 23 verified training endpoints, matched their source, configuration and scheduler charge in the dated ledger. The [separate transfer rehearsal](qualification/README.md#deployment-source-rehearsal) matched 668 files across controller, worker and independent Git reconstruction. The 24 accounting tests passed. The rehearsal used CPU metadata only. It provides no new scheduler visibility, hardware approval or S33 closure.

## 2026-12-29 22:04 UTC

The [training-only placement check](screens/POSITION.md) reproduced the original counts for 16,384 questions, then displaced only unmatched page suffixes. On 3,433 eligible questions, exact recovery went from 3,433 to zero after one position. The filter still accepted 2,389, now all wrong. All 25 tests passed and the two runs produced identical aggregates. Keep the rule out of nomination. This controlled edit does not establish language-model accuracy or behavior on natural documents.

## 2026-12-29 22:06 UTC

[Reusing lexical page choices](../../experiments/icml2027/route_replay/README.md) matched 2,916,352 ordered entries per repetition on generated rows from 16,384 to 524,288 positions. All 208 paired CPU measurements favored preparing the choices once. At a 4,096-position cut and two full visits, median ratios of saved to native selector time were 0.413 and 0.407 across ten cells. Two short two-rank CPU rehearsals matched all recorded loss, gradient, model and optimizer fingerprints. The package passed 27 checks. This warrants an integrated correctness test. No H100 training speed or long-context accuracy has been established.

## 2026-12-29 22:09 UTC

The [equality-pattern analysis](../../experiments/icml2027/placement_bound/README.md) found only one distinguishable placement class on the selected pages and query for 3,060 of 3,433 eligible training questions. A deterministic reader equivariant to vocabulary renaming at fixed auxiliary input has a 33.10% ceiling over the four equally weighted views. Even both raw pages limit this class to 37.42%. These ceilings apply to the controlled edit. We measured no new predictions. Both full passes agreed and 15 tests passed.

## 2026-12-29 22:13 UTC

The [combined training rehearsal](../../experiments/icml2027/stream_combo/README.md) matched both original distributed CPU trajectories across six configurations. Each complete run covered 24 uninterrupted updates, 12 reloads and ten switches from native state. The per-row gradients, model and optimizer fingerprints agreed in both complete invocations. An intervening partial repeat stopped during host memory pressure and produced no result. Eleven tests passed. The next question concerns end-to-end GPU cost and equivalence on the actual shapes.

## 2026-12-29 22:26 UTC

The [working paper](../../paper/icml2027/main.pdf) now includes the paired placement failure, the proof for fixed address weights and the broader limit under ID relabeling. Two clean builds returned identical PDFs. The 19-page draft passed 92 checks, with 18 tables, 81 measured rows and 16 citations reconciled. The placement analysis uses training data only. No new language-model or long-context result follows from the edit.

## 2026-12-29 22:30 UTC

[External token counts](../../experiments/icml2027/prefix_counts/README.md) improved a blocked lexical predictor by 0.001740 nats per suffix token on ordinary training text. The paired interval was [−0.001938, −0.001545]. The fitted shuffle chose zero and coincided with the original reader. The count intervention lost seven related-key answers and raised wrong acceptances from five to ten. It failed the registered linked-answer requirement. The two fits and two scoring passes agreed within each pair. An independent calculation verified the four losses and both intervals. All 27 checks passed. These measurements exclude neural checkpoints.

## 2026-12-29 22:45 UTC

The [lexical replay profiler](../../experiments/icml2027/route_profile/README.md) now checks the generated 1B training fixture against a scalar reference. All eight SHA-256 digests matched across 3,840 rows and 31,457,280 ordered page entries. Memory pressure interrupted the tensor pass after six complete groups. We ran the other two groups separately and rechecked the combined output. The 52 CPU tests include a case where both arms make the same error. No H100 correctness or timing result is available.

## 2026-12-29 23:00 UTC

[Restoring changed copy decisions](../../experiments/icml2027/guarded_counts/README.md) preserved each of 32,768 four-slot proposals across two training packets. Mean lexical loss fell by 0.001310 and 0.001535 nats per suffix token relative to the original. Both improvements also held against a forced shuffled-count adjustment. A majority of rows had higher loss. The direct adjustment lost 36 related-key answers in the first packet and none in the second. Two complete runs matched byte for byte. Independent arithmetic reproduced the losses, restoration counts and all four paired intervals. The 41 CPU checks passed. This clears the requirement for a separate frozen neural comparison, with no change to training.

The [lexical replay worker](../../experiments/icml2027/route_profile/README.md) passed an independent 729-file release rehearsal on the controller and worker paths. Its H100 speed and memory use are still unknown.

## 2026-12-29 23:04 UTC

The [signature lookup](../../experiments/icml2027/signature_dev/README.md) added 66 exact linked answers to S17's protected neural arm. Lookup reached 276/512, compared with 210 for neural or the paired affine rule and 363 for always mixing. The primary lookup gain was 12.89 percentage points [10.55, 15.43]. Related keys accounted for 64 of 66 gains. Single-key net stayed at 4/40. Both recorded runs matched, an independent calculation reproduced every switch and the primary interval, and 30 tests passed. Ordinary-text loss still needs verification. No promotion follows from this exploratory comparison.

## 2026-12-29 23:08 UTC

The [20-page draft](../../paper/icml2027/main.pdf) now includes generated outcomes under the lookup rule and the lexical frequency studies. The inserts separate gains in generated answers from preserved standalone copy choices. Two clean builds produced byte-identical PDFs. The paper suite passed 108 tests. The checker reconciled 19 tables, 84 measured rows and 16 citations. Neural transfer of the frequency change remains unmeasured.

## 2026-12-29 23:33 UTC

The [S21 intervention plan](../../experiments/icml2027/loop_effect/DESIGN.md) fixes the checkpoint and page choices across four decoder plans. The primary diagnostic measures the second update's effect on 16K causal NLL. Keep the separate comparisons across independently trained models and at the first time crossing in the [state report](screens/STATE.md).

The [frequency worker](../../experiments/icml2027/guarded_neural/README.md) passed 25 focused CPU checks after independent review. It now rejects contradictory decisions even if the two resampled upper bounds agree within numerical tolerance. The complete paired text release is still required before the neural frequency analysis.

The full CPU regression run from the [earlier verified source](https://github.com/Joshua-Zhang-Jiaquan/LaLand-V2/commit/3abc43a5a819226d4c1af1c537a09cb6760837550faea46bda2a6e05026b3bc5) passed 2,727 tests in the main group and 27 in the isolated group. The sum of 2,754 excludes the later review additions and the S21 intervention. Scheduler access remains unavailable. S33 is still pending reconciliation.

## 2026-12-29 23:45 UTC

The [four S21 plans](../../experiments/icml2027/loop_effect/README.md) passed 27 synthetic CPU checks. The local weights matched the registered step-512 checkpoint. A CPU generation replay passed its first native comparison. We paused under shared-host memory pressure after three complete linked documents and verified the saved digest. No aggregate estimate is available at this point.

The [base reference audit](../../experiments/icml2027/reference_audit/README.md) verified the public Qwen file inventory and both tokenizer files. Four additional Nex IDs each take one Nex token and between three and four reference tokens. Three offline passes matched. The native comparison now has an explicit entry point for paired tokenization, context checks and local shard verification. All 29 focused tests passed. The weight files were not loaded. No benchmark data were opened.

## 2026-12-29 23:47 UTC

[Day one digest](DAY-2026-12-29.md) · [Long-term goal](../../LONG_GOAL.md)

Rechecked all 14 pending training specifications, the separate seed evaluation release, the local S33 checkpoint and the recorded expenses. The 37 closed receipts reproduced the published 49.9089 H100-hour subtotal. The dashboard still has 23 verified endpoints. Live inventory remains unavailable. Both shared-reader text runs are incomplete. The S21 generation replay is paused with its last completed unit verified.

## 2026-12-30 00:15 UTC

[Precision and storage experiment](../../experiments/icml2027/wide_scan/README.md) · [Registered assumptions for rare text costs](../../experiments/icml2027/activation_risk/README.md)

Both wider scans passed the four registered checks on 47 generated CPU inputs with two cut patterns. Widening the page contractions also reduced a random key-gradient discrepancy. It took 1.815–1.859 times the original median CPU time and held 1.99 times as much extra saved storage. The positive reader still has the lower saved storage cost. Keep all three as diagnostics. The prior 65K H100 failures remain open.

The scalar and stress repetitions were byte identical, and the two timing passes agreed on all numerical and saved-storage observations. All 56 tests for the wide reader and its evidence passed. The separate nine sensitivity checks passed. The S17 text and S21 inference replays have resumed from verified checkpoints after shared host pressure. No new H100 request, held-out access or model advancement occurred. The shared inventory still requires a renewed scheduler session.

## 2026-12-30 00:16 UTC

[Reference first-ID timing](../../experiments/icml2027/reference_latency/README.md) now has a separate, two-pass diagnostic with a blind generation interface and no grading. The observer, its ordinary comparison and the direct local decoder agreed in all eight CPU comparisons, covering 36 synthetic requests at batch sizes one and eight. The network was randomly initialized with 38,672 parameters. The 82 tests across reference latency, metadata verification and the benchmark adapters passed. The reference weights remain unverified locally. There is no 35B latency, accuracy, serving-gate or benchmark result.

## 2026-12-30 00:20 UTC

[Rebuilt draft](../../paper/icml2027/main.pdf) · [Precision reconstruction](../../paper/icml2027/precision_records.py)

The precision appendix now derives its values from four pinned CPU records. The two timing ratios use three decimal places directly from the unrounded medians. Pass B was 1.8149991357, giving 1.815. A previous summary rounded the four-decimal display a second time. There was no change to the raw measurements or decision. The 111 paper checks passed. Two isolated builds produced the same 20-page PDF with 19 tables, 84 data rows and 16 cited works. The official style still emitted an empty-anchor warning and some underfull boxes. There were no overfull boxes or unresolved references. The S17 lexical text replay is complete at 128/128 batches. Its protected counterpart and both S21 studies remain in progress.

## 2026-12-30 00:33 UTC

[Blind prediction capture](../../experiments/icml2027/claim_capture/README.md) now joins the memory interventions and serving outputs to the existing claim review. All 138 capture and audit checks passed. The synthetic transfer rehearsal checked 4,000 memory tuples and 20 serving cells, including a full re-read before grading. It rejected an exchanged model roster and a changed distribution with the same top prediction. Private storage for the full first-token vectors requires about 1.985 GB per distinct paired checkpoint. No confirmation data, reference weights or accelerator runs were used. The real experiment still requires independent custody and the original training and evaluation gates.

## 2026-12-30 00:37 UTC

[Ordinary language cost of sharing S17 pages](screens/SHARED.md#ordinary-text) is now measured. Both development packets finished at 128/128. At 16K the protected page change cost 0.009210 nats per token and ID mixing on those pages added 0.006434. Their combined cost was 0.015644 [0.007910, 0.022984]. The corresponding 4K cost was 0.015592 [0.008914, 0.021967]. The frozen affine gate never mixed in either text panel. This left the cost of the page change intact. Two analyses matched byte for byte and two independent resampling calculations reconstructed 183 paired estimates and intervals each. All 22 public checks passed. The three S21 intervention packets remain in progress. No screen rank or training configuration changed.

## 2026-12-30 00:41 UTC

[The frozen lookup](../../experiments/icml2027/signature_dev/README.md#ordinary-text-decision) passed its exploratory rule relative to protected neural. The two text replays agreed exactly. The lookup triggered once at 4K and never at 16K. Its 4K mean cost was 0.00004230 nats per token. The sole activated block missed all four proposals. [A separate sensitivity calculation](../../experiments/icml2027/activation_risk/README.md#observed-panel) still permits costs above 0.001 under its sampling assumptions. The protected page change remains costly. The new [joint switch](../../experiments/icml2027/route_switch/DESIGN.md) will require the original lexical reference.

The independent frequency-weighting comparison stopped in its first batch before any completed unit. The registered dense versus sparse check failed. The linked and ordinary lookup results above use different frozen measurements and are unaffected.

## 2026-12-30 00:55 UTC

[Table 16 of the draft](../../paper/icml2027/main.pdf#page=15) now covers ordinary loss and the rare-event calculation. A check caught an error in the earlier verbal description of the single accepted block. Its 2.772433-nat miss cost is slightly below the 2.772589-nat maximum because the reader can partially abstain. All stored estimates and the development decision are unchanged. The source check now rejects substitution of the maximum for the observed cost. Both 20-page builds matched byte for byte. The 120 paper checks verified 20 tables, 89 rows and 16 cited works. The official style retained its empty-anchor warning and underfull boxes.

[The two-precision study](../../experiments/icml2027/frequency_audit/DESIGN.md) has started under a new source. A first-pair diagnostic located the original dense mismatch in the neural loss normalization. All 37 focused checks passed before the fresh replay. The original agreement failure stays recorded. The S21 4K panel was paused and resumed under memory limits with its existing digest. No H100 request or new held-out measurement occurred.

## 2026-12-30 00:56 UTC

[The joint page and ID switch](../../experiments/icml2027/route_switch/README.md) passed 49 CPU tests including one-row execution, a generated mixed document, causal isolation, rejection of reordered scores and independent resampling. Two retrospective replays reconstructed 301/512 linked recoveries versus 235 for original lexical neural, an increase of 12.89 percentage points [10.55, 15.43]. They found 66 improvements and no regressions. Sixty-four improvements were on indirect questions. Original single-key recovery stayed unchanged. Always using the protected ID reader recovered 363/512 linked answers, at a larger ordinary-language cost than lexical neural. The mixed-document comparison and full direct execution still require verification. These exploratory comparisons do not alter any training release.

## 2026-12-30 01:01 UTC

[Joint S17 decision](screens/JOINT.md) met the registered development criteria in two byte-identical analyses. Added ordinary-text NLL versus lexical neural was 0.00004230 [0, 0.00012691] at 4K and zero at 16K. All 12 parent sums matched for the mixed document and the direct one-row replay reproduced all eight block sums. The generation comparison is retrospective. Direct generation is still running. Of 66 extra linked recoveries, 64 were indirect. Net original keys stayed at 4/40. No generalization or scaling decision follows.

Three concurrent CPU workers received SIGTERM without a reported Python error. We verified their progress digests at 31/72 S21 generation, 27/128 S21 long text and 13/128 frequency batches. The first and third workers resumed. The two S21 text arms have valid partial digests and are staggered to reduce host pressure. The launcher for the old standalone long-context test stays held.

## 2026-12-30 01:24 UTC

[The fixed-storage synthetic comparison](screens/PHRASE.md) reproduced all 60,480 decisions across two batch and append schemes. The phrase slot recovered 720/720 crowded direct evidence pages versus zero with the original layout. Reranking alone recovered none. No crowded proposal passed the frozen copy gate. No method recovered both required pages in the crowded indirect case. Direct posting updates rose about 29%. The next question is transfer to natural text. The synthetic result cannot establish a language-model improvement.

[The S17 fixed-encoding intervention](../../experiments/icml2027/read_horizon/DESIGN.md) will test the effect of the additive read separately from sparse page choice on the existing development suffixes. All three previous CPU replays were paused at verified boundaries under host memory pressure. The host recorded an additional out-of-memory kill while those workers were stopped. The three replays resumed with verified digests. No training or resource allocation changed.

## 2026-12-30 01:36 UTC

[The anonymous working draft](../../paper/icml2027/main.pdf) now includes the joint decision in Table 17 and the failure to recover both pages under two-hop interference. Two clean builds matched. All 127 paper tests passed, with 21 tables, 93 rows and 16 citations checked. These are exploratory observations. No submission has been made.

[Read horizons](../../experiments/icml2027/read_horizon/README.md) passed 32 CPU tests and matched the input materials for 128 paired batches. [Natural phrase support](../../experiments/icml2027/phrase_transfer/README.md) passed 50 CPU tests. A CPU attempt received SIGTERM after reporting 80 of 128 batches without an aggregate. A fresh run started with fewer simultaneous jobs. The six synthetic checks for the [direct generation verifier](../../experiments/icml2027/route_results/direct.py) passed. The measured generation packet is still open.

## 2026-12-30 01:40 UTC

[The ordinary-text retrieval comparison](screens/PHRASE-NATURAL.md) failed its advancement rule. The phrase layout recovered four extra eligible continuations on net out of 2,048 at 16K, or +0.195 percentage points [−0.293, +0.830]. Overall four-ID coverage declined by one at 16K and two at 4K. No correct four-ID proposal passed the frozen gate. Two fresh processes agreed on the full report. No model replay or training change follows from this posting study. A separate S17 CPU evaluation of the original additive and sparse read horizons began.

## 2026-12-30 01:44 UTC

[The frozen S21 answer replay](screens/S21-LOOP.md) finished all 72 units. Two independent reviews each reproduced 432 estimates and intervals. The projection gained two single-key answers over bypass. After projection, neither additional update changed first-ID or exact-answer correctness on any of the 592 presentations. Two minus one changed linked answer NLL by +0.000062 [−0.000111, +0.000228] nats. These are secondary endpoints. Ordinary causal language loss remains the primary diagnostic.

The long S21 text replay resumed at its authenticated boundary. The original S17 fixed-encoding study reproduced both full and inactive native loss sums on its first real development batches. No locked cases were opened.

## 2026-12-30 01:52 UTC

The [research goal](../../LONG_GOAL.md) now links the completed reader decisions and the remaining controls. In the [21-page anonymous draft](../../paper/icml2027/main.pdf), Table 10 separates the projected state and both recurrent steps at inference. The ordinary-text comparison on page 17 records why the successful synthetic phrase intervention stopped. The checker verified 22 tables, 97 rows and 16 citations. All 135 paper tests passed. Two clean builds produced SHA-256 `4a430287c2fe1af1bd65065e8613c2eb234246a32aee9c7f2aadb3e17f8f0fd3`. The 16K text intervention remains open. No GPU status or advancement decision was inferred from these CPU results.

## 2026-12-30 02:09 UTC

[Benchmark review](../../experiments/icml2027/benchmark_adapters/README.md#timing-and-receipt-boundaries) found two paths that could distort a comparison. An independently committed official score could accompany an invalid choice or an overlong generation. The older standalone receipt parser assumed one GPU, and model clocks used different transfer and decoding boundaries. The paired cost calculation already counted participating GPUs. Both workers now time the same input and output boundaries, and both grading paths verify the worker decision. Use the graded cell for costs. This change has no effect on the screening metrics.

The benchmark suites passed 201 CPU checks. On invented prompts, the original and new timing paths agreed on predictions and charged slots for masked, flat causal and windowed models. An initial test fixture supplied an unsupported pointer width of eight. Repeating with the required width of 64 resolved all six setup errors. No benchmark prompt, target, external weight or locked comparison was used. The 16K text intervention received SIGTERM after batch 36 and resumed from the verified digest. It has since written more batches. Scheduler authentication is still unavailable.

## 2026-12-30 02:18 UTC

[Phase C now checks the restore point on the worker](../../experiments/icml2027/phase_c_intake/README.md#check-the-cursor-again-after-queueing). If the latest pointer vanished or became empty during a scheduler wait, the original trainer could start from zero. The new launcher refuses a changed cursor before the frozen shell starts. No such live restart was observed. The original training, screen and evaluation releases stay unchanged. All 128 relevant CPU checks passed, including inert launches and changed, missing and redirected files.

Two independent read-only passes over all 17 published architecture checkpoints produced the same [startup rehearsal](qualification/restart-17.json). The checks include the two original worker releases, 112 release receipts and two teacher-dependent arms. They stop before nomination and activation. The [replay procedure](../../experiments/icml2027/retention_review/README.md#worker-startup-rehearsal) explains which checks still depend on a reviewed attempt.

All three CPU diagnostic processes were paused after verified records when shared memory pressure rose. The host recorded one additional out-of-memory kill while the workers were stopped. They resumed from their recorded digests. The [S30 design with a matched S29 text comparison](../../experiments/icml2027/ar_effect/DESIGN.md) is registered before measurement. Scheduler reconciliation remains pending.

## 2026-12-30 02:23 UTC

[The flat causal replay](../../experiments/icml2027/ar_effect/README.md) is implemented. All 45 CPU tests passed on generated inputs. The two trained configurations and sidecars matched the recorded step-512 S29 and S30 identities. Two code paths produced the same five source digests. The ordinary analysis will require four complete packets with matching documents and suffixes. The answer analysis is independent. There are no trained-model findings from this intervention yet.

## 2026-12-30 02:38 UTC

The [long benchmark review](../../experiments/icml2027/benchmark_review/README.md) now requires an independent checkpoint roster. A valid-looking training digest inside a recommitted panel had been sufficient for that part of the long review. The [shared derivation](../../experiments/icml2027/benchmark_review/LINEAGE.md) checks the nominated pair at both the terminal position and first approved cost crossing across all registered seeds. It replays the supplied stage histories before any benchmark request. Separate authentication of weights, first-crossing chronology, extra-control histories and custody remains necessary. Obtain fresh analysis IDs before registration.

The wider test run also found that the [Qwen timing probe](../../experiments/icml2027/reference_latency/README.md) still used a retired timer and lacked the native reference tokenizer bytes. The repaired probe uses the common synchronized clock and supplies the local snapshot tokenizer to the verified adapter. The miniature CPU generation receipt was identical across all 36 requests. The combined benchmark, reference and confirmation suites passed 263 tests, including seven cases where a freshly committed panel attempted to substitute training metadata or checkpoints. All data in these tests were synthetic. No reference score, device timing, checkpoint nomination or benchmark access is implied.

[The separate replica study](../../experiments/icml2027/replica_serving/DESIGN.md) targets the 144 GiB full-cache control payload at batch eight. The initial split assigns two rows to each of four devices. The 36 GiB per-device payload excludes workspace, weights and other state. The primary one-GPU serving requirement stays in force.

## 2026-12-30 02:47 UTC

[The preallocated reader and replica accounting](../../experiments/icml2027/replica_serving/README.md) passed 81 CPU tests. Two clean runs yielded identical [aggregate receipts](../../experiments/icml2027/replica_serving/evidence.json). Across 12 synthetic cells at 512 positions, all 13,824 generated IDs agreed with the native reader, the separate metered replay and the unsplit batch. Two tiny BF16 controls also matched their native sparse and hybrid states after 16,384 positions of prefill. These are numerical checks on small generated models. They do not establish long-range recovery or device performance. The supplemental runner cannot approve the primary serving gate.

## 2026-12-30 02:54 UTC

[The frozen S17 joint reader](screens/JOINT.md#execution-and-limits) reproduced all 752 direct development decisions with zero discrepancies in the two recorded losses or correctness flags. Each query prepared one bank. All three aggregate checks agreed, including a separate verification of the margins in each of 72 units. All 75 routing and result tests passed. The 301/512 linked result includes 64 gains on one familiar indirect lookup format. Net single-key recovery remains 4/40. These observations establish replay agreement on the original sample. They cannot establish transfer, speed or a new training outcome.

## 2026-12-30 03:08 UTC

The [1B calendar sensitivity](../../experiments/icml2027/calendar_review/OUTER.md) isolates the last three widths, where the default trainer adds an outer checkpoint. Those widths cover 3,221,225,472 fresh positions per arm. In the two-node case a hypothetical 25% increase in seconds per position at those widths pushes the minimum 16K streamed throughput from 24,565 to 28,215 positions/s per node. Two independent invocations produced the same [table](qualification/outer-rates.json). All 20 calendar tests passed. This is a planning constraint. No 1B device profile or transfer launch took place.

## 2026-12-30 03:21 UTC

[An independent prefix scan](../../experiments/icml2027/direct_match/SYNTHETIC.md) agreed with the lexical fallback on all 252 generated decisions. Requiring singleton counts blocked 14 stale copies and 56 correct copies. Both policies accepted all 14 examples with an absent near key. Reversing replacement age held the counts and observed pair fixed while reversing correctness. The synthetic test supplied the proposals. It cannot establish accuracy of a trained model.

## 2026-12-30 03:27 UTC

The [generated training comparison](../../experiments/icml2027/row_replay/README.md) repeated all eight settings twice. Keeping serial rows and dropping inner checkpoints preserved the measured update and reduced counted matrix work by 14.29–16.18%. Pairing rows left every route and score unchanged but changed gradients in every condition. BF16 global relative L2 discrepancies reached 0.002094. Twenty CPU tests passed. The small models omit the learned copy head. No H100 speed, memory or quality claim follows.

## 2026-12-30 03:35 UTC

[Paired S17 answer selection](screens/DIRECT-MATCH.md) raised original single-key recovery from 4/40 with the joint gate to 39/40 with the singleton fallback. Removed evidence yielded zero. All 512 linked exact indicators stayed the same. The mean net gain was +87.5 points [77.5, 97.5]. The two CPU analyses produced identical bytes. The result uses an existing development panel. Ordinary language and direct policy execution remain pending.

## 2026-12-30 03:41 UTC

[Two prefix-only audits](../../experiments/icml2027/direct_blocks/README.md) reproduced the 4,096 S17 text decisions. The singleton condition permitted 10 additional copy blocks at 4K and five at 16K. Accounting for which documents include more than one decision, both rule comparisons together require 219 matched two-row replays. We added resumable checks for the independent repetition. The inventory establishes panel-specific bounds and leaves the paired loss estimates open.

## 2026-12-30 04:06 UTC

[Selective replay](../../experiments/icml2027/selective_replay/README.md) reproduced the 20 generated settings in fresh processes. All 32 small BF16 updates agreed exactly with native execution. At 1B shape, retaining both layers and vocabulary projections reduced counted work by 15.88% for masked training and 16.16% for causal training. Sampled tensor peaks increased to 40.85 and 42.99 GiB on a fresh 4K segment. The [complete-row design](../../experiments/icml2027/row_retention/DESIGN.md) now accounts for previously committed state and pages. There is no measured H100 speedup.

## 2026-12-30 04:13 UTC

[Two historical posting IDs](../../experiments/icml2027/posting_check/README.md) resolved 45 false vetoes in 132 generated challenges. The check recognized 86 of 89 exact singleton runs and rejected all 43 true repetitions. Overflow still cost three valid matches. The occupancy calculation for longer histories assumes uniform independent draws and conditions on a usable source. The standalone 524K evaluation remains on hold.

## 2026-12-30 04:23 UTC

Scheduler access remains unavailable. There are [23 verified endpoints](LATEST.md), one additional local S33 endpoint awaiting scheduler reconciliation and fourteen outstanding screens. No new GPU work was submitted. The [S17 horizon audit](../../experiments/icml2027/horizon_results/README.md) and the S21 ordinary-text study resumed after a shared CPU memory spike. The first unsealed fallback text pass was stopped before producing an aggregate. Two complete [batch-sealed runs](../../experiments/icml2027/direct_blocks/README.md) must agree before the conditional model execution check. The 38-arm roster and locked data boundaries remain unchanged.

## 2026-12-30 04:40 UTC

Two [new storage probes](../../experiments/icml2027/transfer_storage/README.md#december-30-capacity-update) verified local file publication, integrity and locks. Recheck capacity ahead of confirmation and transfer. The [S17 precision](../../experiments/icml2027/frequency_results/README.md) and [S30 depth](../../experiments/icml2027/ar_results/README.md) aggregate auditors passed 24 synthetic tests. Model measurements for those comparisons remain pending.

## 2026-12-30 04:43 UTC

The [complete-phrase check](../../experiments/icml2027/phrase_guard/README.md) certified all 720 crowded direct keys with the source supplied. When the lexical lookup had to select the source it returned none of those 720 pages. The longer-match rule accepted 32 stale addresses per history and all 720 unsupported missing-rival proposals at the short length. Both full generated runs agreed and all 50 tests passed. Preserve the existing reader. The results distinguish the ability to certify a particular phrase from the ability to find the current answer.

## 2026-12-30 04:48 UTC

The [next round](NEXT-ROUND.md) has 14 locally checked training configurations and one separate S24 evaluation. Training accounts for 3,758,096,384 positions. S33 awaits reconciliation. The [time-limit scenarios](qualification/remaining-dec30.json) assume one attempt per pending job with no queue delay. The 16K S21 text pass finished shortly after this review. Its 4K partner still needs completion and both lengths require paired analysis.

## 2026-12-30 04:59 UTC

All 128 [S17 horizon batches](screens/READ-HORIZON.md) finished. Two independent reviews of the packet matched. Restricting additive writes while retaining full exact search improved suffix loss by 0.003346 nats/token. Restricting lexical search alone improved it by 0.011005 and removed 1,191 distant page slots. Check distant bindings before proposing a change. Keep all 38 screen recipes fixed.

## December 30 at 05:13 UTC

Scheduler access returned. The [untied S33 endpoint](screens/s33-untied-s42.json) has a successful receipt covering 1.967 H100-hours. Two fresh exports agreed byte for byte. Two independent builds of the [paired table](screens/README.md) agreed and preserved all earlier rows. There are [24 verified endpoints out of 38](LATEST.md) with 48.12 H100-hours billed to those screens.

S33 trained at 411,347 positions/s with 98.50% GPU busy time and 72.14 GiB per card (90.58% of board memory). Its matrix estimate was 61.1 TFLOP/s per card. Busy time alone cannot establish peak arithmetic throughput. Compared with S21, untied weights raised text NLL by 0.0421 [0.0346, 0.0496] and reduced linked recovery by 1.95 percentage points [−3.32, −0.39], or ten fewer of 512. These are pointwise 95% paired development intervals at seed 42. Keep the registered selection rule.

The [next round](NEXT-ROUND.md) began with three priority-4 requests for eight H100s each. At 05:12 UTC, S10 and S34 training and the separate S24 seed evaluation were queued, with eight other shared commitments. This fills the 32-H100 limit. No S33 retry was submitted. The CPU text replays resumed from verified units after a precautionary stop during host memory pressure. No confirmation cases were opened.

## December 30 at 05:24 UTC

The S33 update added a report link inside a Python file covered by the 98-file Phase D dependency check. Restored the frozen file and moved the link into the [publication script](../../scripts/icml2027-screens.py). The public table still matches byte for byte. The 98 dependency digests, six Phase D parent tests and 51 development analysis tests passed. No training source or job changed.

Two private reconstructions of the nomination preview matched. All 18 available component and control profiles qualified at this stage. Fourteen screens remain, all single-pass. Keep the roster open and retain teacher preparation charges for S23 and S24. The [binding horizon reader](../../experiments/icml2027/binding_horizon/README.md) passed 22 synthetic tests and confirmed input compatibility across 752 queries. No new accuracy result is inferred from that check.

## December 30 at 05:28 UTC

Two full CPU sweeps of the [memory and recomputation comparison](../../experiments/icml2027/row_retention/README.md) agreed in all 24 settings. The arithmetic savings at 1B shape carried through 65,536 positions and cost roughly 23–25 GiB more sampled tensor memory. The new 131K boundary adds a second activation checkpointing decision. No training implementation has changed. The S10, S34 and S24 evaluation requests remained queued at this check.

## December 30 at 05:30 UTC

A synthetic [duplicate admission test](../../experiments/icml2027/dispatch_guard/README.md#duplicate-experiment-names) exposed a competing attempt that counted against GPU capacity but lacked a local ledger entry. The guarded admission now checks live experiment names before creating a new attempt. The 82 guard, intake and handoff tests plus 133 controller and downstream operations tests passed. At 05:29, shared commitments remained at 32, with 24 queued for this project and eight running in the other project. No conflicting live duplicate was observed.

## December 30 at 05:32 UTC

The [16K position bound](../../experiments/icml2027/region_bound/README.md) excludes region credit for S15, S16 and S20 under the original reader. The newest evidence region is 118. Their respective candidate regions are 127, none and 125–127. This rules out the 14/20 region threshold at step 8,834 for these unchanged paths. It leaves answer accuracy open. Two calculations matched, and five tests passed.

The frozen reporting check required subtraction telemetry for S16 even though the linear reader returns before subtraction. The [reviewed adapter](../../experiments/icml2027/nomination/README.md#reporting-a-linear-only-reader) verifies the registered S16 path and the absence of that sample on all eight ranks. The 111 nomination, continuation, handoff, parent and finalist tests passed. A fresh S33 export matched the original byte for byte. Two nomination previews agreed with the previous 18 results, rates and ordering. The reviewer implementation digest changed. The S16 hardware result is still pending. No gates or training sources changed.

## December 30 at 05:42 UTC

The [read-only timing check](../../experiments/icml2027/crossing_review/README.md) reconciled 18 cost histories twice and passed 20 generated and public readback tests. The [S24 receipt and aggregate checks](../../experiments/icml2027/seed_results/README.md) matched the observer in the training release and passed 20 producer and auditor tests. The S24 evaluation and S10 and S34 training were queued in the 05:41 scheduler check. No continuation target was set.

## December 30 at 05:56 UTC

The [S24 development evaluation](screens/STATE.md#does-aligning-the-sampling-seed-help-the-persistent-latent-model) succeeded. Aligning the prefix and query seeds changed the linked latent states but left exact recovery at 229/512 linked and 6/40 single-key. Linked first-token loss rose by 0.000431 nats. We retained the historical screen scores. Two exports agreed byte for byte and the eight public aggregate tests passed.

At 05:55 S10 and S34 were training. With S24 closed, we admitted S11 at priority 4. The next scheduler read showed 16 running and eight queued H100s for this project plus eight shared commitments. No new training seed was used.

## December 30 at 06:02 UTC

The [dense single-pass control S34](screens/s34-dense-s42.json) completed 512 updates. Its 16K causal loss was 6.6297, near the current S30 point estimate of 6.6271. S34's loss rose by 0.0466 nats per token from 4K to 16K on identical suffixes. It recovered 0/512 linked answers and had zero net single-key recovery in both languages. The [paired comparison](screens/README.md) shows that S21 improved linked exact recovery by 47.27 percentage points but had 0.3953 higher text loss than S34. These are different recipes at equal exposure and one seed.

The synchronized profile measured 424,391 positions/s, 98.67% GPU busy and 71.93 GiB per device (90.31%). S34 cost 1.773 scheduler H100-hours. Both exports, both paired recomputations and both private nomination previews agreed. The [25 verified endpoints](LATEST.md) cost 49.90 H100-hours in total. S34 passed profile qualification. Thirteen results remain before nomination.

S10 and S11 were running and S35 was queued after S34 exited. The 16 running cards, eight queued cards and eight other commitments filled the shared cap. A CPU replay stopped after unit 96 of 128 and retained its verified progress file. No GPU training was interrupted by that stop.

## December 30 at 06:08 UTC

The [S10 write gate](screens/s10-write-s42.json) lowered 16K causal loss from 7.4289 for S08 to 7.4041. The [paired difference](screens/README.md) was −0.0248 nats per token [−0.0435, −0.0061]. Both recovered 0/512 linked answers and zero net single keys. S10's own 16K loss remained 0.0882 above its 4K loss. The 411,781 positions/s profile measured 98.38% GPU busy and 71.96 GiB per card (90.35%). This single-seed comparison supports a small text improvement under this recipe only.

The scheduler briefly returned an unresolved commitment while S10 exited. We waited for a verified terminal receipt before admitting S12. The following snapshot showed S11 and S35 training, S12 queued and eight shared commitments. Two exports, paired replays and nomination previews matched. [26 of 38](LATEST.md) screens are verified at 51.88 scheduler H100-hours. All 20 profiles beyond the objective stage passed, with 12 results outstanding.

## December 30 at 06:15 UTC

The [Phase C admission checks](../../experiments/icml2027/phase_c_intake/README.md) now rebuild the public ranking for every completed model before a continuation. They retain original development, replay and telemetry commitments through queued starts and pauses. The [scoring path](../../experiments/icml2027/phase_c_handoff/README.md) checks capacity twice and verifies individual scores before aggregation.

All 126 focused CPU tests passed. The private dry run reproduced 20 screening reports and their ranking inputs. Two read-only billing paths agreed on 47 receipts and 32 committed cards. Repartitioning the same 20 development outputs into the expected worker layout checked 5,120 document records and 800 trials against one common case digest. This check used simulated worker headers. It did not time inference or evaluate a new checkpoint. No Phase C operation has been approved or launched.

## December 30 at 06:18 UTC

[S11](screens/s11-gated-s42.json) used combined forget and write gates. Its 16K text loss was 7.4167. The [paired difference](screens/README.md) versus forgetting alone was −0.1977 nats per token [−0.2314, −0.1665]. Against writing alone the difference was +0.0125 [−0.0069, +0.0329]. Against additive weighting it was −0.0123 [−0.0308, +0.0067]. All four adjusted readers recovered 0/512 linked answers. These are pointwise document intervals over one training seed.

S11 measured 414,081 positions/s, 98.53% GPU busy, 71.85 GiB per card and 1.964 scheduler H100-hours. Both exports, paired analyses and private previews matched. All 21 post-objective profiles qualify for consideration. [27 verified screens](LATEST.md) cost 53.84 H100-hours. S12 and S35 were training with S13 queued under the shared 32-H100 limit. The windowed S35 control had reached 128 steps with lower training throughput than the dense control. A final paired comparison awaits its endpoint.

## December 30 at 06:28 UTC

The first [fixed-decoder comparison](screens/AR-CONTROLS.md) found similar causal text loss for S30 and S34 and a 42.77-point advantage in linked exact recovery for S30. Single-pass S29 had a similar advantage. Six synthetic checks passed and both exports matched. The [gate analysis](../../experiments/icml2027/gate_panel/README.md) passed three synthetic checks. It awaits both unadjusted screens.

Staged the [Phase C scoring code](https://github.com/Joshua-Zhang-Jiaquan/LaLand-V2/commit/b313f143a2821a56aaec009ca5d5796960ac899969ce7326e8bf8a6d22fee9b4) separately from the original screen workers. Two local checks verified all 930 release entries and reproduced the controller and worker identities from both source trees. The release manifest digest is `603dea705883df403684173ef00aba1e4cccecc3cf835fd51ea85cc65a7267bc`. This is preparation only. No model was nominated and no finalist scoring job ran.

## December 30 at 06:31 UTC

The [unadjusted additive model](screens/s12-add-unadjusted-s42.json) reached 7.7472 text loss. Relative to S08, removing count adjustment increased loss by 0.3182 [0.2705, 0.3682] on ordinary 16K text and 0.6940 [0.6493, 0.7389] on linked answer tokens. Both models recovered 0/512 linked answers. These [paired development comparisons](screens/README.md) use one training seed. Retain count adjustment for this additive recipe while awaiting the combined gate result.

S12 measured 420,482 positions/s, 99.06% GPU busy, 72.35 GiB per card and 1.904 H100-hours. Both exports, paired analyses and nomination previews matched. [28 verified screens](LATEST.md) cost 55.74 H100-hours and all 22 post-objective profiles so far qualify. Ten results remain.

The other project finished and S12 exited successfully. S15 and S16 each entered the queue at priority 4 after an eight-card opening was verified. At 06:31 S13 and S35 were running with those two jobs queued, totaling 32 commitments.

## December 30 at 06:49 UTC

Both [S13](screens/s13-gated-unadjusted-s42.json) and [S35](screens/s35-window-s42.json) completed. Two independent reports, two paired reconstructions and two previews agreed. The 24 component and control screens all passed eligibility review. Six prior objective screens bring the total to 30 of 38, at 62.74 billed H100-hours. A fresh rehearsal replayed the full 24-run ranking and all eight retained evidence checks each for S12, S13 and S35. No finalist was selected.

[Count adjustment](screens/MEMORY-GATES.md) reduced additive 16K loss by 0.3182 nats/token. With both gates the reduction was 0.0288 and its interval included zero. No gated variant recovered a linked answer. The [window control](screens/AR-CONTROLS.md#sliding-window-control) led ordinary loss by 0.5791 over S30 but took 5.056 billed H100-hours and recovered no linked answers. A trace audit found 69.3 times as many fused attention calls as dense S34. The timing comparison remains conditional on this implementation.

After terminal reconciliation S18 and S19 each received one eight-card reservation at priority 4. S15 and S16 started, bringing the shared group to 16 running and 16 queued. The next comparisons cover the retained background and the three remaining single-pass controls.

## December 30 at 06:54 UTC

The paired [S21 text diagnostic](screens/S21-LOOP.md#ordinary-text) is complete at 4,096 and 16,384 positions. On the 16K panel, two minus one changed loss by −0.00000031 nats/token [−0.00003165, +0.00003056]. Every domain interval included zero. Projection alone remains a useful control. The earlier generation comparison had no exact-answer changes between projection, one and two iterations. Two reviews reproduced all 310 text estimates and intervals. CPU interruptions delayed the shorter run, which resumed at verified batch boundaries.

The separate S17 read-horizon answer study started on development prompts. These diagnostics leave the ranking, active screens and all held-out work unchanged.

## December 30 at 06:57 UTC

A [timing rehearsal](NEXT-ROUND.md#how-closely-can-we-match-training-cost) identified tight margins on the first regular saves for two plausible finalists. No continuation was authorized. The [window audit](screens/AR-CONTROLS.md#where-s35-can-use-history) bounds S35's structural reach and rules out passing the 524K recovery gate with this geometry. Twenty-six CPU tests covered the audit, the separate tile grouping prototype and timing calculations. No long-context or held-out evaluation was run.

## December 30 at 07:03 UTC

S15 and S16 completed and their independently generated reports matched byte for byte. All 26 component screens passed the preliminary eligibility checks. Two previews agreed that six screens remain. Together with the six objective runs, the 32 verified endpoints cost 66.58 H100-hours. The ranking rehearsal and eight input preservation checks per new run passed.

[Historical search](screens/READERS.md) gave 235 extra linked answers and four additional net single-key recoveries. Lexical S17 raised ordinary 16K loss relative to recent-only S15 by 0.0354 [0.0066, 0.0648]. Throughput was within 0.2%. Neither S15 nor S16 selected a target region on this panel. The remaining memory controls test how to avoid counting the same evidence twice.

S20 and S36 each received one eight-card reservation at priority 4 after the earlier workers closed. S18 and S19 were running at the last inventory. Together they commit 32 H100s. The separate 524K test remains stopped.

## December 30 at 07:06 UTC

The [confirmation controller](../../experiments/icml2027/confirmation_ops/README.md) now binds a single designation across the six training runs and their 131K observers. A replay of the [development selection](../../experiments/icml2027/selection_proof/README.md) must agree with the approved registration. Each admitted training update records eight logical matrix counts. The [closure check](../../experiments/icml2027/paired_closure/README.md) reconciles both endpoints, all five lengths and the extra passes required for checkpoint replay.

The combined suite passed 197 CPU tests after updating the synthetic release fixture to include the selection verifier. The full 11,778-update accounting test uses invented counts and genuine schedule coordinates. It contains no model run or training tokens. The [numerical audit](../../experiments/icml2027/confirmation_qualify/README.md#numerical-check-for-version-2) records a tiny observed CPU backward discrepancy. Version 2 adds a plain restored pass for comparison on a fresh eight-H100 qualification. The previous hardware result belongs to an earlier release. No confirmation case was opened or paired training started.

The unchanged Phase C scoring archive and the local reader again returned identical software identities after the 32-screen update.

## December 30 at 07:19 UTC

S18 and S19 completed. The two reads of each aggregate matched byte for byte. Both [paired comparisons](screens/README.md) use S08 as their reference at the same 268,435,456 positions, one training seed and 512 updates. Direct subtraction raised 16K text loss by 0.0264 nats per token [0.0053, 0.0479]. Leaving read contributions in the linear background raised it by 0.0799 [0.0523, 0.1108]. S08, S18 and S19 each recovered 0 of 512 linked answers. The intervals describe variation over paired documents. The change in linked answer loss and the difference in 4K versus 16K benefit both span zero for each comparison. A clean subtraction diagnostic at one sampled update does not rule out later numerical sensitivity.

The shared guard admitted S37 and S38 separately at 24 committed H100s before each request. At 07:19 UTC S20 and S36–38 were all queued. The roster has 34 verified endpoints costing 70.43 scheduler H100-hours including all six objective runs. Two independent previews and the intake rehearsal agreed on 28 qualified component records. Both new arms passed replay of eight preserved records each. No 2,048-step model has been selected. The confirmation smoke archive also passed two local verifications of 960 files. It has no allocation yet.

## December 30 at 07:27 UTC

S20 and S36 began on two eight-H100 workers at priority 4. S37 and S38 were still queued. The [allocation projection](../../experiments/icml2027/transfer_storage/README.md#december-30-before-the-four-continuations) shows room to continue four models at this point. The illustrative case leaves 440.81 GiB after the remaining screens and four continuations, falling to 91.72 GiB through the six 200M confirmation runs. Check again before either commitment. Both storage probes ran locally. No model state moved.

The [anonymous draft](../../paper/icml2027/main.pdf) now contains the fixed-weight loop test, memory comparisons and autoregressive window control. Two independent builds produced identical 24-page PDFs. The evidence checker verified 27 tables, 121 rows and 16 citations. The limitations on single-seed development comparisons still apply.

## December 30 at 07:44 UTC

S20 and S36 closed successfully. Two independent reconstructions matched for each report, for the paired screen file and for the autoregressive comparison. The [correction comparison](screens/CORRECTION.md) finds S20 at 7.1924 nats per token, a 0.2366 reduction relative to S08. The resident reader also reduces historical reach, so the difference cannot establish a benefit from eviction alone. Both models had zero complete linked answers. The [linear control](screens/AR-CONTROLS.md#linear-attention-control) trails S30 by 0.1483 nats per token on ordinary 16K text and 219 correct linked answers, with higher training throughput. Neither comparison holds trainer time fixed.

The 36 verified screens cost 74.32 scheduler H100-hours. The nomination preview and private intake rehearsal agree on all 30 component records. The current four by the published ordering are S35 and S27 for one pass, S30 and S28 for repeated updates. No final shortlist has been committed. S37 started on eight H100s at priority 4. S38 and a synthetic [eight-card restart check](../../experiments/icml2027/confirmation_qualify/README.md) were queued. The check uses generated inputs and has no promotion authority. Its immutable deployment hash is `a8a741f7381d59ad127cfb7aff7e5ef55322e6d70cc4910f8a71f6607e9ebc32`.

## December 30 at 07:55 UTC

The [distributed synthetic restart](qualification/README.md#eight-h100-metered-restart-on-december-30) passed on eight H100s with the new work counter. The scheduler and worker receipts agree on successful closure. The version 2 archive passed 3,788 CPU tests across two groups. None of these results qualifies a 200M arm or permits access to confirmation data.

S37 and S38 both began training. Over the first 100 measured updates after 20 warmups the trainers reported 469,385 and 310,590 positions per second respectively. Trainer samples of GPU activity, independent board sampling within updates 21–120 and full-job averages use different intervals. Their step-128 first routes each missed the target pages on all 40 original probes. The [paired route protocol](../../experiments/icml2027/query_replay/DESIGN.md) waits for the verified step-512 reports.

## December 30 at 08:00 UTC

The [S37 sparse control](screens/s37-sparse-s42.json) finished at 268,435,456 positions with a charge of 1.840 H100-hours. Two exports and paired analyses agree. Relative to the 4K window control, S37 lowered text loss by 0.6190 nats and improved the 4K minus 16K context benefit by 0.0396 nats. Its own 16K loss remained 0.0069 nats above 4K. Neither control solved any of the 512 linked answers. S30 solved 219, at 0.6165 nats higher 16K text loss. See the [paired estimates](screens/AR-CONTROLS.md). The 37-run scheduler total is 76.16 H100-hours. All 31 complete component reports passed the nomination checks, with S38 outstanding. No continuation, confirmation or held-out evaluation was authorized.

## December 30 at 08:06 UTC

The [hybrid S38](screens/s38-hybrid-s42.json) finished at 6.0271 nats on ordinary 16K text, 0/512 linked answers and zero net recoveries in each language. The 38 screens used 78.798 billed H100-hours. Every original report was reconciled, and both independent 32-component previews produced the same ranking. The new [public audit](qualification/shortlist-38.json) reproduced all 32 qualifications, the picks and the [clock interval](qualification/clock-fit-dec30-38.json) twice. Both clocks and reports bind to the seed-42 screen endpoints. The [continuation plan](NEXT-ROUND.md) calls for S37, S27, S30 and S28 at a common 16K span. The scheduler showed zero commitments in the shared group after S38 closed. No private proposal or new training allocation had been authorized at this cutoff.

## December 30 at 08:14 UTC

The [trained query timing replay](screens/AR-CONTROLS.md#how-much-does-the-timing-of-the-query-explain) finished twice on both controls. The first route missed all 40 exact evidence pages in each model. The next route selected four in S37 and six in S38, leaving 36 and 34 misses, respectively. All next-read evidence candidates survived the final ranking. The new [coverage study](../../experiments/icml2027/query_coverage/DESIGN.md) will distinguish missed hash collisions from the page representation and posting limits. This diagnostic changes neither model nor selection.

## December 30 at 08:19 UTC

The [four development jobs](finalists/README.md) entered the queue with 32 H100s committed, zero running and 112 H100-hours reserved. The public and private nomination calculations agreed exactly. A PyTorch import cycle stopped the first local S37 preview before admission. Preloading the controls module resolved it. All four workers retain the original release. The [figure and CSV](../../experiments/icml2027/finalist_figure/README.md) give the step-512 starting points, excluding any later training.

## December 30 at 08:23 UTC

Two [independent runs per model](../../experiments/icml2027/query_coverage/README.md#what-the-trained-lookups-missed) reproduced the previous development replays and decomposed failures by retrieval stage. On the next query, exhaustive scoring selected the evidence in 27/40 S37 and 28/40 S38 prompts, compared with 4/40 and 6/40 under the trained readers' original index. The high-ranking pages missed by the index were usually absent from all four matching buckets. The [prospective comparison](../../experiments/icml2027/query_multiprobe/DESIGN.md) holds the posting budget at 64. The continuation recipes and selection rules are unchanged.

## December 30 at 08:27 UTC

The four priority-4 continuations remained queued with zero running. They have not consumed any additional training positions. The [working draft](../../paper/icml2027/main.pdf) now reports duplicate-page correction, all five autoregressive attention controls and the two trained retrieval replays. Two independent builds produced identical 25-page PDFs with SHA-256 `0a57ebabec00cb0b82c5cfb85cac86449399938bbb4cb95097997342fa6606b1`. The 184 standard-library tests passed. The checker verified 29 tables, 130 data rows, 16 citations and the source commitments. The template produced its existing empty-anchor warning on the affiliation notice. No overfull boxes were reported. The manuscript remains a development draft.

The [budget sensitivity calculation](../../experiments/icml2027/finalist_budget/README.md) reproduced all four possible pairings. At unchanged 16K profile rates, six 10B runs project to 305–346 trainer H100-hours before added costs. Amortizing the 2,048 forecasts gives 382–451. Assuming final evaluation overhead grows linearly with length and ordinary training prices stay fixed, no pair has a shared 524K cost window in that scenario. The data do not yet establish long-width training or evaluation prices. Retain the 2% tolerance. Check feasibility before any confirmation registration.

One local text replay process exited by signal 15 after unit 78 of 128. Its progress digest was verified before resuming. This CPU calculation is outside the finalist decision.

## December 30 at 08:32 UTC

Each [64-slot lookup](../../experiments/icml2027/query_multiprobe/README.md#step-512-results) reproduced twice. Reading more angular buckets improved later hits on both models while increasing actual index traffic. No policy resolved the first-read timing issue. The [last-token intervention](../../experiments/icml2027/boundary_read/DESIGN.md) is a separate CPU-only development diagnostic. The four training jobs remained queued. Scheduler events indicated insufficient node capacity, principally CPU requests. Each job uses the same priority, project, group and node configuration as its successful screen.

## December 30 at 08:48 UTC

S27 and S28 resumed from their own step-512 checkpoints. Both reached [step 768](finalists/README.md#matched-positions-at-step-768), with lower text losses across all four domains than at 512. The small gap between them narrowed. Two jobs were using 16 H100s. S30 and S37 were waiting for 16 more. The four reservations stayed within the 32-card maximum. Protect the first qualifying checkpoint in the 43.54-second window for each model.

The [boundary intervention](../../experiments/icml2027/boundary_read/README.md) passed 18 generated tests twice and loaded both authenticated checkpoints on CPU. The S37 diagnostic began with private recoverable prompt pairs. The [timing sensitivity analysis](../../experiments/icml2027/eval_timing/README.md) passed seven tests and reproduced all 49 modeled scenarios. Fixed work and growing prompts must be measured separately before relying on a projected 524K evaluation cost.

## December 30 at 09:04 UTC

The [four-way step-768 review](finalists/README.md#four-models-at-equal-positions) verified 12 payloads, the original development commitments and aligned target suffixes. S37 had the lowest language loss at 5.42349 nats per token. The more distant prefix still raised loss slightly on every model. The new grid checks did not measure retrieval.

S27 and S28 crossed the approved trainer budget at [steps 1,205 and 1,182](finalists/crossings-27-28.json). Both exited cleanly. The controller independently checked optimizer counters, costs, retained states and the shared allocation before each restart. S27 resumed. S28 was queued while S30 and S37 continued. The total of 24 running and eight queued cards filled the cap.

The separate [offline cost witness](../../experiments/icml2027/cost_witness/README.md) passed nine generated tests, including all 128 possible 524K training steps. It checks whether the original cost decision can also be inferred from measured costs and development events. It does not recover the original pre-evaluation timestamp or change the registered worker. The long training comparison has not started.

## 2026-12-30 · Four terminal receipts and iterative reader v1

The [daily review](DAY-2026-12-30.md) compares the verified automatic endpoints. All models favored the shorter prefix. The [next experiment](../../experiments/icml2027/iterative/README.md) holds the archive and retrieval budget fixed while changing the read query. The independent scoring allocation uses the original development protocol and release.

## 2026-12-30 11:33 UTC

All eight [independent scores](DAY-2026-12-30.md#independent-scoring-at-matched-cost) passed review. S37 led in text prediction. S27 led in net exact recovery at matched cost. The registered comparison selected S30 and S37 for development review. Proceed to controlled reader profiling. Confirmation remains sealed. The repeat evaluation cost 5.6956 H100-hours.

## 2026-12-30 11:51 UTC

The [eight profiles](iterative/README.md) finished cleanly. The scheduler charged 5.73778 additional H100-hours. The ledger had zero remaining commitments before the four A0, A2, A3 and A4 continuations were accepted. Each uses eight H100s, priority 4 and an upper bound of 60 minutes for the continuation to 512. Keep A5 on hold pending A4 versus A2. All step-120 states are retained privately.

## 2026-12-30 12:47 UTC

[All nine Round A screens](iterative/README.md#round-a-at-512-updates) completed at seed 42. A4 had the lowest NLL, but its advantage over projection-only A1 was 0.08%. A3 recovered the most answers. Feedback removal left every exact count unchanged. Do not promote. Test individual repairs against A4 on the same cycle-one monitor. The scheduler charged 23.64667 H100-hours for the nine screens. A transient disagreement between the scheduler list and a terminal read blocked the first ledger refresh. A second read resolved it before any new admission. With eight other GPUs committed, three eight-GPU repair profiles entered the queue.

## 2026-12-30 13:30 UTC

[Cycle one closed at 512 updates](iterative/README.md#cycle-one-decision). The local mixer gave the lowest loss at 6.54815, with zero net English and six net Chinese answers. A3 recovered the most at 10/40. No model met the bilingual floor, and no repair improved both loss and net recovery over A4. Hold all extensions, confirmation and transfer. All 26 development allocations closed successfully. They cost 33.92 H100-hours. The full ledger charged 183.64 hours with zero LaLand commitments. Eight GPUs from another group still counted toward the shared limit.

## 2026-12-30 14:49 UTC

[Second cycle](cycle-two/README.md) completed eight hardware qualifications. All found the correct page on every retrieval probe. No complete answers yet. Cumulative scheduler use was 189.1511 H100-hours before the first four 512-update continuations. The new reference is Qwen3.5-4B with 1B flat and 2B combined H/L parameter ceilings. Both 4B reference variants passed file and tensor verification.

## 2026-12-30 15:24 UTC

[Cycle two](cycle-two/README.md#decision-after-512-updates) completed all eight screens. Each second read lost two net answers and increased language loss. Diffusion lost five answers against its deterministic control. Cumulative scheduler use reached 203.80 H100-hours. No 2,048-step extension selected in this cycle. The next development design targets address selection in the retrieved pair. The first Qwen3.5-4B shared-text diagnostic establishes a substantial remaining language gap.

## 2026-12-30 15:36 UTC

The first third-cycle worker wave encountered a shared write quota. Three workers failed while staging the tokenizer. The fourth stopped advancing during the second checkpoint write. The lead stopped that allocation, reconciled the four terminal scheduler receipts, and retained the incomplete temporary file separately with verified byte identity. No affected model is eligible for review. The failure cost 0.92 H100-hours, bringing total charges to 204.72.

A private alternate volume passed a write and readback test. All 111 pilot and campaign accounting records matched after copying closed ledger metadata. The original submission root is on hold and the new one uses the same dispatch lock. Prior completed checkpoints remain in place. The recovery release uses fresh identifiers and the same scientific configurations and cases. Start with one hardware profile before concurrent work.

Rescoring the cycle-two F1 checkpoint on the same CPU BF16 platform as Qwen yielded 2.343445 bits per byte, compared with the GPU measurement of 2.343526 on the identical 16 development continuations.

## 2026-12-30 15:47 UTC

The direct alternate-volume profile exited with code 127, no startup record and zero billed runtime. The approved training project and the notebook have different storage mounts. A bounded checkpoint transfer now uses their common private staging directory and verifies the file content at the destination. Fresh and restarted synthetic transfers passed, including a checksum rejection. The next job is a single real hardware qualification. No training checkpoint from a completed run was relocated.

## 2026-12-30 16:08 UTC

[Initial third-cycle intervention](cycle-three/README.md) found that removing alignment reduced 40/40 exact answers to zero, while disabling feedback left all 40 intact. Two other endpoints failed transfer. Their scheduler hours are included and their scores are excluded. Four simultaneous synthetic transfers passed with a fixed-size reusable file per worker. The separately scored [Qwen3.5-4B-Base diagnostic](cycle-two/qwen4b-base-development.json) yielded 0.5411 bits per byte on the same 16 shared development continuations.

## 2026-12-30 16:31 UTC

All eight [replacement profiles](cycle-three/README.md#matched-hardware-profiles) passed checkpoint transfer and replay verification. The six aligned models scored 40/40 against 1/40 and 0/40 for the two unaligned baselines. Single reads already achieved that ceiling. The secondary latest-entry diagnostic remains well below the ceiling. Continue to 512 updates under the same seed and layout.

## 2026-12-30 17:36 UTC

All [eight screens](cycle-three/README.md#eight-screens-at-512-updates) passed review after one failed transfer was charged and the affected continuation rerun. The 512-step aligned readers recovered 40/40 answers each versus 9/40 in both unaligned controls. FF led on 16K loss and the shared 4K development sample. The campaign had used 235.1889 H100-hours before dispatching the four approved 2,048-step extensions. The single- and two-read pairs test the effect of feedback within each architecture.

## 2026-12-30 17:48 UTC

[Four 512-step replays](cycle-three/README.md#interventions-at-512-updates) agree on the source of the binding gain. The F2 natural-text intervention shows a 2.57% alignment effect and only a 0.00308% feedback effect. A stale alias in the shared staging directory interrupted the inbound F2 restart stream. The source was verified again, and a fresh buffer continued the remaining frames. The original worker verified the complete digest before starting the extension. Its scheduler bill includes time spent waiting.

## 2026-12-30 18:40 UTC

The four [2,048-update endpoints](cycle-three/README.md#four-extensions-at-2048-updates) passed review. All four scheduler receipts closed successfully, including the original F2 job with its replacement transfer process. The ledger reached 260.9822 H100-hours, with no outstanding commitments. No confirmation or transfer hours were used. The single-read control led within both architectures. Hold promotion under the approved three-cycle plan.

## 2026-12-30 21:52 UTC

All [final CPU interventions](cycle-three/README.md#final-intervention-results) completed on the unsealed development panel. The flat and H/L readers both benefited from alignment. Neither showed reliable evidence for feedback at step 2,048. The reconciled scheduler ledger still shows 260.9822 H100-hours and zero commitments.

## 2026-12-31 · Round four registration

The revised plan extends method development with one fixed seed. Each model targets a complete 10B-position staged curriculum. The round requires at least 500 hours of credited optimizer work before a scientific decision. The [schedule and controls](../../experiments/icml2027/cycle_four/README.md) preserve the 32-H100 cap and the overall budget. The scheduler ledger had charged 260.9822 H100-hours before this round.

## 2026-12-31 01:21 UTC

The four [16K qualifications](cycle-four/README.md) closed with 1.6264 credited and 2.8133 billed H100-hours. Host review now verifies the three frozen tensors separately and persists verified scheduler closures. All four resumed workers passed restart checks and are training toward update 8,834 on 32 H100s. The [daily report](DAY-2026-12-31.md) distinguishes the second memory query from the direct predictive-state comparison. No method decision is due.

## 2026-12-31 02:19 UTC

The [2,048-update measurements](cycle-four/README.md#update-2048--1073741824-positions-per-reader) total 27.0872 credited H100-hours at matched exposure. The flat second read had lower loss at both 4K and 16K. H2 had higher loss than H1. The extra 12K positions have yet to reduce absolute loss reliably. All four runs continue.

## 2026-12-31 04:20 UTC

All four models crossed 24 trainer H100-hours. The [cost-matched comparison](cycle-four/README.md#matched-exposure-and-trainer-time) shows a 0.456% F2 loss reduction relative to F1 and identical repeated-span net recovery. This is a single-seed interim observation. Through 6,144 updates the four readers had accumulated 81.3302 credited hours. Two separately scheduled diagnostics briefly raised shared commitments to 48, with 1.4844 additional hours charged to the diagnostic ledger. Those allocations closed. Four training workers remain active at 32 H100s.

## 2026-12-31 05:24 UTC

The [16K stage](cycle-four/README.md#first-stage-complete) closed at 4,631,290,880 positions per reader. All four gates passed independent replay and the round had accumulated 116.9887 credited H100-hours. All four workers entered 65K qualification after receipt reconciliation. The separate CPU intervention replay started from the retained F2 and H2 checkpoints.

## 2026-12-31 09:38 UTC

All four workers passed 65K qualification. During the continuation all four [scheduler allocations stopped simultaneously](cycle-four/README.md#65k-qualification-and-interruption). The shared checkpoint at update 9,728 passed payload and optimizer audits. Four private backup sets were verified. The ledger has 520.9489 billed campaign H100-hours and zero live commitments. The 500-hour minimum for this round remains unmet. Hold GPU resubmission pending clarification of the stop.

## 2026-12-31 10:10 UTC

[Job-level evidence](cycle-four/README.md#budget-diagnosis-and-recovery-check) confirms four budget terminations. The alternative-project preview passed with zero committed research cards. No jobs were submitted. The [F2 intervention](cycle-four/README.md#what-did-the-second-correction-do) found little change in causal NLL when the second correction was removed. Copy alignment remained essential for the repeated-span panel.

## 2026-12-31 10:16 UTC

The four [fixed-read state recipes](../../experiments/icml2027/state_loop/README.md#training-and-scoring-integration) passed the private teacher and panel checks. The new development panel covers 232 causal suffixes and 40 retrieval controls. The 22 model and trainer tests and 143 recovery, ledger and gate checks passed on CPU. No student GPU results are available.

## 2026-12-31 10:26 UTC

All four [65K recovery jobs](cycle-four/README.md#december-31--65k-recovery-queued) were queued at priority 4 with 32 H100s committed. Each request binds the original release and its verified update 9,728 checkpoint. The maximum additional reservation is 256 H100-hours. No new updates are credited at submission.

## 2026-12-31 13:14 UTC

All four [65K workers resumed](cycle-four/README.md#december-31--65k-training-resumed). The publisher verified the saved trajectory against the private logs, reproduced all 12 paired estimates and intervals and checked 64 rank-level restart records. The [development evidence](../../experiments/icml2027/cycle_four_findings/README.md) supports a small F2 advantage over F1 at 16K. The extra benefit from longer input remains uncertain.

## 2026-12-31 18:40 UTC

All four readers completed the 65K gate and are training at 131K. The [day log](DAY-2026-12-31.md) tracks verified checkpoints and costs. The [two-length study](../../experiments/icml2027/dual_history/README.md) limits how much distant matches can raise loss over one episode. The [updated comparison](../../experiments/icml2027/source_65/ENDPOINTS.md) separates improvement in language loss from the value of a longer neural history. Both diagnostics are on the training stream.

## 2026-12-31 19:32 UTC

The four 131K training profiles closed at step 11,002 and all four continuations were running. F2 leads on prediction and H2 on revised recall. All four [full-window losses](../../experiments/icml2027/window_gain/SUMMARY.md) remain worse than the same weights with a 4K crop of the constructed histories. The next [in-stage measurement](../../experiments/icml2027/within_width/README.md) requires all four 11,394 checkpoints. No new student was launched.

## 2026-12-31 19:58 UTC

[Ordinary text](cycle-four/README.md#december-31--ordinary-language-at-11264) favors F2 at step 11,264. The extra advantage from longer input is still uncertain. [Continuous histories](../../experiments/icml2027/source_far/README.md#step-10882) show sensitivity to distant tokens through the linear state after a boundary correction. The [guarded sparse predictor](../../experiments/icml2027/guard_replay/README.md) lowers average harm relative to the equal-prior baseline. A simpler matched-budget control remains competitive. The registered training decisions and data restrictions are unchanged.

## 2026-12-31 20:19 UTC

The [two-source training study](../../experiments/icml2027/source_262/README.md) and [shared-cost comparison](../../experiments/icml2027/terminal_cost/DESIGN.md) have fixed inputs or rules. Only two continuous sources have the required reach. Actual scoring depends on the original training decisions. The [daily record](DAY-2026-12-31.md) includes the sparse gain concentration and predictive-state CPU tests.

## 2026-12-31 20:48 UTC

[F1 finished 131K training](cycle-four/README.md#december-31--first-131k-completion). Its eight-card qualification for 262K was queued. The three other 131K continuations were active. [Two CPU replays](../../experiments/icml2027/state_device/README.md#generated-distributed-restart) checked the new predictive-state adapter on four tiny students after an explicit checkpoint reload. The active four readers retain the original trainer.

## 2026-12-31 21:06 UTC

The two flat readers [completed 131K training](cycle-four/README.md#december-31--flat-readers-after-131k-training) and moved into 262K qualification. F2's 16K loss reduction was 0.3845% at the last step. The effect specific to increasing context from 4K to 16K remains unresolved. Its native loss on the [Qwen comparison](../../experiments/icml2027/shared_stages/TRAJECTORY.md) was 1.30816 against 0.56448 bits per target byte. Confirmation and test remain sealed.

## 2026-12-31 21:20 UTC

[H1 finished 131K](cycle-four/README.md#december-31--h1-completes-131k-training) and joined F1 and F2 in 262K qualification. H2 remained at 131K. All 32 cards were active at the snapshot. [Admission calculations](../../experiments/icml2027/state_admission/TABLES.md) include a separate bound allowing partial pauses. No predictive student or confirmation job was requested.

## 2026-12-31 23:20 UTC

[F1 qualified at 262K](cycle-four/README.md#december-31--first-262k-profile) and started the continuation to step 11,650. Across eight cards the post-warmup rate was 59,591 positions/s. All four readers were active. The [fixed 131K analysis](../../experiments/icml2027/fixed_131/README.md) will compare the same histories at different training stages.

## 2026-12-31 23:43 UTC

[Four 131K endpoints](cycle-four/README.md#december-31--all-four-readers-finish-131k-training) and the [two flat 262K profiles](cycle-four/README.md#december-31--flat-readers-at-the-first-262k-profile) passed verification. All four readers were running at 262K. F2 led the ordinary metric, H2 had the most correct revisions at 131K, and Qwen3.5-4B led the shared 4K panel. The [working paper](../../paper/icml2027/README.md) includes the 131K comparisons.

## 2026-12-31 23:55 UTC

[Round four reached 500.2938 eligible H100-hours](cycle-four/README.md#december-31--training-credit-exceeds-500-hours) after H1 passed 262K qualification. F1, F2 and H2 were running. The H1 continuation was queued at the cutoff. The [matched CPU timing](../../experiments/icml2027/aligned_span/TABLES.md) separated prompt processing time from the effect of a second query. No candidate has been selected for confirmation.

## 2027-01-01 00:23 UTC

[H1 passed its restart](DAY-2027-01-01.md) and all four workers continued at 262K with 32 cards combined. The paired student input check reproduced 5,760 rows across three widths. A new sparse prediction rule will test whether limiting the impact of distant copies over short intervals can retain the mean improvement over buffered history.

## 2027-01-01 00:43 UTC

Four active 262K workers occupied 32 H100s. The [two training-only comparisons](DAY-2027-01-01.md#0043-utc--what-does-the-older-text-contribute) reproduced on CPU. Capping distant votes reduced worst-span losses at a cost in mean likelihood. The half-state reader passed only the history-exchange check. The [factorial follow-up](../../experiments/icml2027/count_cross/DESIGN.md) isolates the role of the count.

## 2027-01-01 01:05 UTC

F1 passed update 11,600 on the existing 262K run. Four workers remain active. The [next three controls](DAY-2027-01-01.md#0105-utc--three-checks-before-the-262k-decision) separate decoder calibration, safe sparse copying and generation with two distant operands. The new controls are outside the admission process.

## 2027-01-01 01:26 UTC

The [sparse comparison and accounting update](DAY-2027-01-01.md#0126-utc--sparse-prediction-on-the-training-histories-and-a-qr7-profile) reproduces the earlier probabilities after a numerical repair. The uncapped reader retained a lower average loss. Another launch path briefly brought the shared running count to 40. Its profile finished successfully, and the four-reader inventory returned to 32. The additional 0.1889 H100-hours count toward diagnosis.

## 2027-01-01 01:29 UTC

[Another controller](DAY-2027-01-01.md#0129-utc--four-more-eight-card-requests-on-the-shared-project) added four eight-card requests after the previous profile closed. The inventory showed 64 running. The original four-reader controller held new admissions until the scope and 1,530.67 additional reserved H100-hours were reconciled.

## 2027-01-01 01:43 UTC

The [confirmed split](DAY-2027-01-01.md#0143-utc--separate-qr7-capacity-confirmed) resolves the earlier hold. The original readers and QR7 each had 32 H100s running. The temporary QR7 allocation expires January 3 at 01:16 UTC. The phase budgets and the 7,500-hour campaign limit remain fixed. The January profile was authorized and is billed once.

## 2027-01-01 02:14 UTC

[Step 11,514](DAY-2027-01-01.md#0214-utc--first-matched-262k-panel-and-f1-at-524k) favors F2 for ordinary and constructed language modeling at equal training positions. The added advantage from a longer prefix remains uncertain. F1 passed both probes at 11,650 and began 524K training. No method has passed all promotion criteria.

## 2027-01-01 02:36 UTC

[F2 at 524K and the first five context mixtures](DAY-2027-01-01.md#0236-utc--f2-passes-both-gates-and-starts-524k-training) are verified through the first 524K save and the 262K profile respectively. F2 retains a 0.39% ordinary advantage at equal positions after 262K training. Mixing context lengths helps on ordinary text. A gain over 4K on the 262K histories remains uncertain.

## 2027-01-01 02:55 UTC

[Three readers at 524K](DAY-2027-01-01.md#0255-utc--three-readers-at-524k-and-the-qwen-comparison) and one at 262K. The same-text F2 results improved versus step 9,728 on all 16 texts but trailed Qwen3.5-4B throughout. A 4K predictor with a longer sparse index is under evaluation.

## 2027-01-01 03:20 UTC

[The projection rehearsal](DAY-2027-01-01.md#0320-utc--keeping-recent-evidence-while-using-a-longer-index) met its worst-span limit. The simpler matched mixture had slightly lower mean loss. H1 passed its 524K restart, the 262K short reader replayed exactly and the final short-reader protocol is fixed.

## January 1 at 03:43 UTC

F1, F2 and H1 continued at 524K. H2 reached 11,583 of 11,650 at 262K. The [new measurement](DAY-2027-01-01.md#0343-utc--where-the-shorter-reader-saves-time) shows 58.95% less paired process CPU time for one generated 262K request with a shortened neural prompt. The continuation index still covered the full prompt. Most savings occurred before the first prediction. Preserve the matched training schedule and the separate [source tracking comparison](../../experiments/icml2027/copy_path/README.md).

## January 1 at 04:04 UTC

The [four original runs](DAY-2027-01-01.md#0404-utc--four-mib-for-the-524k-continuation-index) reached 8.7165B–9.2870B positions. Three were at 524K. On generated histories two compact indexes each reproduced exact continuation candidates across 6.35 million prefixes and reduced fixed arrays to 4 MiB. Neither met the CPU timing criterion. The version that removes duplicates on insertion avoided a slow forced miss.

## 2027-01-01 04:43 UTC

[Two continuous training sources](DAY-2027-01-01.md#0443-utc--two-real-sources-beyond-262k) both disfavored extending F2 from 262,144 to 266,240 positions. The controlled opening swap had opposite signs on the two sources. Registered a separate conditional test of the remote key and value association. Two-rank CPU trajectories matched across both reuse optimizations. Three original readers continue at 524K and H2 at 262K.

## 2027-01-01 05:20 UTC

[Four matched 262K endpoints](DAY-2027-01-01.md#0520-utc--all-four-262k-results) put F2 first on ordinary language loss, with an estimated gain of 0.3406% over F1 at common optimizer cost. H2 led on revisions with 35 correct of 40. Each reader retrieved all original facts but lost to a 4K crop on packed text. The common 4K text panel still favored Qwen3.5-4B on every text. Three readers trained at 524K and H2 queued.

## January 1, 05:37 UTC · Paper update

The [internal draft](../../paper/icml2027/main.pdf) and [results](DAY-2027-01-01.md#0520-utc--all-four-262k-results) cover four readers through 262K. F2 led on ordinary language, H2 on revisions and 4K beat 262K on identical packed development targets for every reader. The primary 10B comparison remains pending. The synthetic state-loop worker passed the local checks. No hardware result follows from these checks.

## January 1, 06:13 UTC · The limit of repeated linear reads

The [paper](../../paper/icml2027/main.pdf) now bounds attention concentration for any number of queries on one unchanged bank. The [interactive calculation](../../experiments/icml2027/read_envelope/README.md) varies the minimum attention share and the exclusion rule. Exact sparse retrieval remains outside the bound. The [row reuse experiment](../../experiments/icml2027/row_clock/README.md) passed generated CPU replay. Its speed effect remains unmeasured.

At 06:13 UTC all four original readers were running at 524,288 positions per sequence. F1 had reached 9.7483B training positions, F2 9.6896B, H1 9.5722B and H2 8.9430B. H2 completed two restart comparisons on eight ranks with a maximum sampled absolute difference of 1.46 × 10⁻¹⁰. Its separate execution replay passed with 1.24 × 10⁻¹⁰. The saved step 11,652 establishes continuation. The full profile through step 11,770 and the primary endpoint at 11,778 are pending. The four requests used 32 H100s and QR7 used its separate 32. The standalone evaluation stayed stopped. The sealed split remains unopened.

## 2027-01-01 06:35 UTC

At 06:35 UTC F1, F2, H1 and H2 had respectively processed 9.8238B, 9.7651B, 9.6477B and 9.0101B training positions. All four remained in the 524,288-position profile on eight H100s each. QR7 used its own temporary allocation of 32. No additional request was made. Step 11,652 was the latest verified save in each run. The first 524K profile closes at 11,770, eight updates before the 10B endpoint. The standalone test remains stopped and the held-out split stays sealed.

The [matched stage table](../../experiments/icml2027/stage_results/README.md) and [new training data design](../../experiments/icml2027/paired_tails/README.md) distinguish usable history from total training positions. The proposed paired records are overwhelmingly mathematical. Training on them remains a prospective experiment.

## 2027-01-01 08:46 UTC

F1, F2 and H1 finished all 10,000,000,000 positions and passed the [524K development check](../../experiments/icml2027/gate_margins/DECISIONS.md). H2 was in its 120-update profile at 9.4464B positions. Eight H100s served this last reader and QR7 retained a separate 32. The [settled optimizer time](../../experiments/icml2027/stage_account/TABLES.md) reached 727.8460 H100-hours. [Campaign room](../../experiments/icml2027/qr7_account/TABLES.md) was 4,756:46:32 in hours, minutes and seconds after all open reservations. This includes a full hold for QR7.

F2 leads F1 by 0.01506 nats at equal exposure. Both recovered every distant original. F1 generated eight complete answers and F2 zero on the separate [262K arithmetic task](../../experiments/icml2027/sums_262/README.md). See the [daily measurements](DAY-2027-01-01.md#0846-utc--three-readers-complete-10b-positions).

## 2027-01-01 12:00 UTC

F2 has the best ordinary 16K loss of four completed 10B runs. It saves **0.419%** [0.229%, 0.603%] over F1 at the same estimated optimizer cost. The [common cost analysis](../../experiments/icml2027/terminal_cost/README.md) falls short of the 0.5% target. All four retrieve every distant original fact, but the [new value](../../experiments/icml2027/literal_control/TABLES.md) arrives just 108 tokens before the query. No reliable ordinary benefit specific to using more context emerged.

The [matched 524K replay](../../experiments/icml2027/remote_endpoint/README.md) did not pass the joint language criterion. A [short neural window with a long continuation index](../../experiments/icml2027/short_endpoint/TABLES.md) beat the native long reader in 20 of 20 pairs. Evidence for useful information in the oldest positions remains inconclusive. Qwen3.5-4B still leads on all 16 shared texts.

The [four training records](../../experiments/icml2027/stage_account/TABLES.md) closed with 770.9687 qualifying H100-hours. The next step is an arithmetic and restart diagnostic using generated D2 inputs. The [full report](DAY-2027-01-01.md#1200-utc--four-readers-finish-10b-positions) records why confirmation stays sealed.

## January 1, 12:39 UTC — Implementation check failed

The [trained F2 comparison](../../experiments/icml2027/endpoint_correction/README.md) shows no resolved benefit from executing its second correction on ordinary text. [All ten tiny readers](../../experiments/icml2027/page_comparison/README.md) also failed to combine two retrieved values at the tested budget. The [D2 hardware check](../../experiments/icml2027/diagnostic_summary/README.md) passed both restarts but failed all three cross-implementation comparisons. Hold timing and training. The [bill](../../experiments/icml2027/diagnostic_account/TABLES.md) and [updated manuscript](../../paper/icml2027/main.pdf) are available with the [daily report](DAY-2027-01-01.md#1239-utc--checkpoint-evidence-and-a-failed-d2-comparison).

## January 1, 13:12 UTC — Check the offset shortcut

The [generated comparison](DAY-2027-01-01.md#1312-utc--combining-retrieved-values-and-rechecking-d2) found a strong dependency on matching token offsets and familiar IDs. Test what learned page values retain before extending this result to language modelling. A [stricter D2 qualification](../../experiments/icml2027/stable_device/README.md) is ready for the device check. Timing remains blocked.

## January 1, 14:41 UTC — Exact replay and a rate below the budget target

The [strict D2 check](../../experiments/icml2027/stable_device/TABLES.md) passed 5/5 comparisons. On generated inputs the 131K rate was 78,518 positions/s [78,469, 78,565] per eight H100s. The [next measurement](../../experiments/icml2027/unit_device/README.md) isolates decoder and vocabulary changes. The next 10B training round still needs a feasible timing plan. The [generated reader study](DAY-2027-01-01.md#1441-utc--strict-replay-and-the-training-speed-gap) separates high probe accuracy from the end-to-end failure.

## January 1, 15:22 UTC — Candidate for one-read deployment

F2 [retained its advantage with one read](../../experiments/icml2027/first_read/TABLES.md) at 16K. The reduction was 0.4011%, below the 0.5% target. The [six generated language models](../../experiments/icml2027/soft_pairs/TABLES.md) still solved no complete layouts. The [isolated decoder](../../experiments/icml2027/unit_summary/TABLES.md) took one third as long under replay. Whole-step numerical and speed checks are pending. [Full development note](DAY-2027-01-01.md#1522-utc--one-read-at-inference-and-replaying-the-decoder).

## January 1, 16:22 UTC — Complete step replay

D2 reached [137,633 positions/s](../../experiments/icml2027/graph_device/TABLES.md) with replay, **1.7529×** the earlier strict rate. The matched inputs and metrics passed all 120 updates. [One-read F2](../../experiments/icml2027/first_latency/TABLES.md) reduced block preparation without a consistent request-level benefit. [The distant association](../../experiments/icml2027/remote_association/TABLES.md) was inconclusive and [the learned distance](../../experiments/icml2027/quadratic_trial/TABLES.md) failed. [Measurements and decisions](DAY-2027-01-01.md#1622-utc--full-update-replay-and-predictive-memory).

## 2027-01-01 16:42 UTC

The [one-read result and next device protocol](DAY-2027-01-01.md#1642-utc--one-read-and-the-cost-of-repeat-work) are documented. We rebuilt the [paper](../../paper/icml2027/main.pdf) twice and reproduced its new appendix. The next generated comparison has an independent eight-card, 20-minute ceiling. No new training or test data were used.

## 2027-01-01 17:08 UTC

The [generated component study](DAY-2027-01-01.md#1708-utc--two-faster-components-and-a-failed-repair) closed after 140 billed seconds on eight H100s. Two independent replays verified all eight reports and 0.3111 H100-hours. Move both changes to the [combined numerical check](../../experiments/icml2027/combined_device/DESIGN.md). A [position repair loop](../../experiments/icml2027/alignment_repair/TABLES.md) failed the joint development criterion.

## 2027-01-02 01:54 UTC

[Four QR7 workers](DAY-2027-01-02.md) were running on 32 H100s. F1 led on recent development routing scores. All four recent averages were negative. The original four final checkpoints remain at step 11,778. Retain F2 for language modeling and test a frozen contextual reader against the [same-prefix controls](../../experiments/icml2027/context_trial/DESIGN.md).

The [January 1 timing](../../experiments/icml2027/combined_device/TABLES.md) reached 158,939 positions/s on eight H100s with generated 131K D2 rows. All 120 metrics matched. The [calibrated 16K lookup](../../experiments/icml2027/calibrated_cache/TABLES.md) helped the fixed 4K neural reader on ordinary text. At distances beyond 262K the paired estimates remained uncertain. The [draft](../../paper/icml2027/main.pdf) reports these distinctions.
