# Conditional third cycle · alignment inside the selected pair

**Development design.** The model keeps the second cycle's writer, reader, copy gate and autoregressive decoder. One new path ranks possible continuations inside the two historical pages already returned by lexical lookup. The synthetic checks below establish indexing, likelihood and learning behavior. Training on language data, hardware qualification, fresh development scoring and promotion remain open.

## Mechanism

1. For each slot, compare the latest completed page and the already emitted tokens with each historical page by token equality. Four shifts by 1, 2, 4 and 8 accumulate contiguous diagonal runs. The source alignment stops at each page boundary. No future token can reach the current prediction.
2. For a proposed source at position j, let L be the number of tokens that match immediately before j and the prediction slot. Add a prior of log(1 + L⁴) for a contiguous continuation. The exponent is an exploratory choice. The decoder can scale this contribution down or up.
3. Also find the longest run ending at each source i whose matching endpoint lies among the most recent 16 visible tokens. Transfer the same log score from i to j through a distribution over all 31 signed displacements j − i. A shared projection from the causal hidden state predicts this distribution and the two contribution weights. Subtract the uniform distribution before transport, giving zero transfer at initialization. The projection receives no source offsets, token labels or task metadata.
4. Add both adjustments to the second-cycle pointer log probabilities. Normalize across the available historical addresses. A separate learned signed coefficient multiplies the change in log normalizer to adjust the copy-versus-vocabulary log odds. This coefficient starts at zero so that stronger alignment initially changes only which token is copied. Both training and generation use the same normalized mixture, summing repeated IDs. Missing pages have zero copy mass.

The current block can differ between calls to the decoder using one prepared bank. The adjustment therefore travels with each call's hidden states in 32 extra channels. Only the pointer reads them. The vocabulary projection consumes the original hidden channels. The prefix IDs come from the previous block in the packed input or the existing last archive chunk. The model does no second lookup and adds no persisted tensors to the carry.

Use `cycle_three.model.Model(preset(arm, size))` with the second cycle's arm names. The additional FF option uses a fixed query for two flat updates, analogous to HF. Use `alignment=False` in the preset for an independently trained control or `no_alignment=True` in the prediction diagnostics for an intervention. The existing `no_feedback`, `no_memory`, `no_copy` and forced-page diagnostics remain available. Pair each evolving reader with its own single-read and fixed-query controls before attributing any advantage to feedback.

| Size | Original | Aligned | Added |
|---|---:|---:|---:|
| Development | 200,671,489 | 200,693,283 | 21,794 |
| Transfer | 994,343,201 | 994,395,459 | 52,258 |

The count includes both towers where applicable. The archive still grows with context. Temporary costs also matter. At four rows of 16,384 tokens per rank, the explicit FP32 displacement matrices occupy 64 MiB, the adjustment 8 MiB and the concatenated FP32 states 168 MiB at development width. These are tensor sizes. Measure peak memory including autograd, checkpoint replay and the rest of the model on hardware.

## Synthetic stress tests

Run from the repository root on a single CPU thread.

~~~bash
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -B -m pytest -q -p no:cacheprovider experiments/icml2027/cycle_three/tests
python -B -m cycle_three.synthetic
~~~

The untrained tiny F2 comparison supplies both historical pages, randomized source rank, uniformly permuted synthetic IDs, shared spans of 2–11 tokens, and destination starts spanning 0–29. It greedily generates three tokens. Each identical input is also scored against an unrelated token outside the selected pair. This is a deliberate contradiction to test the cost of overconfidence.

| Setting | Complete copies / 240 | First-token NLL | Unrelated-token NLL |
|---|---:|---:|---:|
| Alignment disabled | 0 | 4.5461 | 4.5755 |
| Aligned, zero initial confidence adjustment | 240 | 3.9593 | 4.5755 |
| Aligned, force full confidence adjustment | 240 | 1.5406 | 5.1719 |

The full confidence setting raised unrelated-token NLL by 0.5964 nats, motivating the conservative initialization. The same synthetic generator informed this decision, so this comparison is exploratory. With two identical matched histories followed by different continuations, both aligned settings recovered only 123/240 complete copies. Pure matching cannot resolve such ambiguity. The zero confidence adjustment protects the initial probability of absent IDs but still redistributes probability among retrieved IDs.

A second experiment freezes the neural network and uses neutral hidden states, neutral evidence logits and a uniform vocabulary. Each of two independent fits optimizes only the offset, scale and reliability biases using next-token NLL on 160 batches of 16 artificial rows. A gap of 1–7 random tokens separates the matched history from prediction. Training uses even source endpoints and destination slots. Evaluation uses odd endpoints and slots. With a consistent displacement of −3 or +3 within a fit, the learned offset peaked at the corresponding displacement and achieved 128/128 first tokens in each evaluation, up from 3 and 2. This tests translation to unseen positions under the same relation. It does not establish accuracy for mixed relations, unseen displacements, real language, learned retrieval, or a feedback benefit.

## Development design

The 512-step flat and hierarchical reader pairs in cycle two both lost two net recoveries with a second read. Both also increased 16K loss. Test whether a better address inside the selected pages allows the new query to help. Use a factorial comparison of flat and hierarchical writers with four conditions in each. FB and HB are the unaligned two-read controls. F1 and H1 use aligned single reads. FF and HF repeat the initial aligned query. F2 and H2 evolve the aligned query. The primary comparisons are F2 against F1 and H2 against H1. Check feedback against FF and HF, and compare alignment itself against FB and HB. Keep the latent reader deterministic in this set. Count all parameters including both H and L.

Use seed 42, 524,288 positions per update, the same order, teacher-free losses and eight H100s. After qualification, test at 512 steps, then select at most four for 2,048 updates. Preserve single-read controls when extending an evolving reader. Assess feedback and alignment separately. Prioritize the writer with the best joint prediction loss and net recall. Record predeclared checkpoints when trainer time first reaches two and six H100-hours. Report actual elapsed cost including scoring and saves even if it overruns the requested crossing. The paired confidence intervals use 10,000 stratified resamples and cannot account for seed variability with one seed.

The fresh suffix is the final 256 tokens of each 16,896-token development sequence. Exclude targets with special tokens or duplicate 256-token sequences in the earlier target spans. Two QA examples have special tokens and three repeat earlier targets. Use the first 59 eligible examples in each domain for equal weights and 236 unspliced continuations in all. Each of the two retrieval languages has 20 new prompts with two placements per depth decile, using documents 20 through 39. Source overlap with the linked diagnostic makes that diagnostic unsuitable for independent replication.

The proposed cycle requires a fresh snapshot, all eight previous screen receipts and the same numerical, memory and restart checks as cycle two. Approval to perform development experiments does not establish eligibility for confirmation. Apply the original causal, recovery, cost and context requirements before advancing.

## Storage recovery

The training and notebook projects can both access the pilot volume. Only the notebook can see the larger private store. The original direct launch on the private store exited before training. The second recovery version starts a worker on the common volume and verifies the launch code, input bundle, manifest, full release and checkpoint digest. A temporary directory on the worker hosts the usual trainer. All runtime checks still apply.

For each submitted attempt, run the corresponding storage process on the notebook with the same pinned source, private attempt folder and pilot. It must remain online throughout the allocation.

~~~bash
python -m cycle_three.transfer store "$ATTEMPT" "$PILOT"
~~~

The store process sends the reviewed restart checkpoint and receives the final retained checkpoints, trace files and worker logs. Each file moves through a single preallocated 8 MiB buffer with a final SHA-256 comparison and readback. The worker requires a matching acknowledgment to finish successfully. An interrupted allocation can lose untransferred intermediate state. A missing acknowledgment or receipt blocks continuation. The scheduler bill includes startup and transfer. The trainer clock excludes the external transport. Use the full scheduler bill for resource planning and report both clocks.
