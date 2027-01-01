# Two-rank D2 update rehearsal

The opt-in [driver](driver.py) compares a fresh tiny native D2 student with the tiny [CPU mirror](../state_device/README.md). It exercises real Gloo reductions, two serial rows per rank, two optimizer updates and one restart per mode. It accepts no data directory, checkpoint, device, width, arm or seed arguments.

## Run locally

Use a host with room for the parent and two independent Python workers. From `experiments/icml2027` with the project dependencies installed, run

~~~sh
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m generated_step.driver
~~~

The command sets Gloo to loopback. A temporary directory holds only its rendezvous store. Each rank keeps its own serialized state in RAM. The parent prints one JSON record from shared memory after both children exit successfully. For a caller-owned two-rank CPU Gloo process group, call `generated_step.driver.run()` on both ranks and retain one returned record. The caller owns cleanup in that case.

## Fixed comparison

- Each build seeds the tiny frozen teacher and the tiny D2 student separately with 42, including the rebuild after a save. Both use CPU FP32 parameters. The real training target helper supplies detached FP32 teacher outputs. Each student forward uses BF16 autocast with caching disabled.
- The [generated rows](ROWS.md) use absolute steps 10,883 and 10,884, width 256 and a global batch of four. Three rows contribute all 256 positions. One contributes its final 16 answers. Rank zero gets row 0 then 2, rank one gets 1 then 3. The link moves from rank zero to rank one. Both steps use four 64-position segments in two groups. The tiny planner requires both 256 and 288 entries in its configuration. Only width 256 runs.
- Both AdamW groups use `Recipe.lr(step, cycle_four.replay.TOKENS[step])`. These absolute positions only determine the scheduled rate. The actual AdamW counters start at zero. The driver uses the original unfused CPU optimizer, fixed 64 MiB DDP layout, [state_trial.update._step](../state_trial/update.py), global denominators, 1.0 gradient clipping threshold and optimizer step. The first backward uses `no_sync()`. Only the second synchronizes. The candidate receives its own input plan and vocabulary lease for the entire forward and backward of each row.
- The restart deserializes the first update with strict student loading, restores both AdamW groups and checks fingerprints before DDP initialization. Gradient storage is excluded at load. The separately regenerated target projection is included in the model fingerprint. Each mode then requires the complete second update record to equal its own uninterrupted second update, including the local first-row gradients.

## Reading the record

Each mode lists its teacher and initial state digests, two updates and the repeated second update. The enclosing update step is absolute. Each rank's `step` is its local optimizer counter. Input fingerprints include the actual teacher targets. The two `local` gradient hashes must differ. The synchronized `preclip` and post-clip `gradients` hashes, parameters, optimizer moments and counters, group settings and scalar fingerprints must agree across ranks.

Cross-mode comparisons require matched initialization, teacher, row identities, input fingerprints, group settings, learning rates and geometry. `compare(native, candidate)` accepts named CPU FP32 tensors of identical shapes. Each element and each training scalar must have absolute error at most `max(1e-5, 0.002 * max(abs(x), abs(y)))`. The summary records maximum absolute error, maximum fraction of this bound and exact equality separately. The tensor check covers parameters, buffers, both moments and all three gradient snapshots on each rank.

Clock inputs are deterministic placeholders for the existing FP64 MAX collective. No timing, memory or throughput is reported. The rehearsal uses the same process group after rebuilding DDP. It cannot establish process-failure recovery, full-width memory safety, GPU arithmetic, training quality or eligibility. It reads no trained weights or authentic examples and creates no training credit or ledger entry.

### Reproducing the first arithmetic check

The [lighter launcher](local.py) uses the same two rank functions with a standard-library parent and a private temporary rendezvous. Run `python -BS -m generated_step.local` from the same directory under the settings above. It rejects missing output, an unexpected arm or worker count and six-minute overruns. The PyTorch launcher above is an alternative for environments with more parent-process memory.

In the first local rehearsal with PyTorch `2.8.0a0+5228986c39.nv25.06` the two generated objectives were 4.5731790694 and 4.5580874244. Preclip norms were 0.09417571 and 0.43435791. Both comparisons and both second-update restarts matched exactly, including local pre-reduction gradients. The two first-row gradient fingerprints differed across ranks as expected. The canonical record with a trailing LF has SHA256 `d89a7a69e67c65325b8eb081bc8c470f219c31f4525fc4e92615c5d1fcb523bd`. These two updates exercise the implementation. They provide no language modeling or GPU performance estimate.

### Does reusing decoder values or page choices change either rank?

Use `python -BS -m generated_step.joint` in the environment above. The [combined check](joint.py) binds private functions to the same driver. It runs the unmodified comparison and repeats it with [projection reuse](../row_projection/README.md), [lexical reuse](../state_route/README.md), and both together on the candidate. Each treatment must reproduce the complete baseline record and the same counters on both ranks. Each update still assigns two different serial rows to each rank.

Two independent launches returned the same canonical summary, SHA256 `7fdd5c0ca467269b5e1a0d71c8c6b95d3c813a94ce6d1625e5a7a41c0afc7d68`. Both reproduced the unmodified trajectory digest above. The first and second generated objectives, local and reduced gradients, clipped gradients, model, optimizer and restarts matched exactly in all three treatments.

On a 256-position row, 16 decoder projections made 16 BF16 conversions over 64 ordinary and 64 replayed linear calls. Their retained values used 73,728 bytes. The lexical treatment retained 256 bytes of page numbers and reused the four original shortlists on four segment replays. Its posting references covered 24 MiB in total. The checkpoint mechanism already retains most of those buffers. The cache also retains the final posting. These are storage counts. They leave device bandwidth, peak memory and end-to-end training speed open.

The [separate numeric check](../generated_device/README.md) uses the other fixed launcher binding, `python -BS -m generated_device.rehearse`. It replays the unmodified candidate against complete FP32 references. None of these commands alters the active worker.
