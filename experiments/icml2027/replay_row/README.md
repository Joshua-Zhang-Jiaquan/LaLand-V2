# One graph forward and one graph derivative per segment

[Paired H100 measurements](../unit_summary/TABLES.md) · [Static buffers](../decoder_replay/README.md) · [Streamed training](../state_device/README.md)

The isolated replay ran 3.003 times as fast as the isolated decoder
control. This adapter tests whether that saving survives the surrounding
checkpoint and distributed training. It changes only the 28-layer
causal stack and final normalization for a 200M D2 student at 131,072
positions. The CPU mirror uses four layers and 256 positions. Both require
complete segments. The vocabulary loss remains unchanged.

## Data flow

Construct `Session(machine.ddp.module)` once on a freshly restored
[student](../state_device/__init__.py). Only do this after the last device
move and distributed wrap. Enter `with session.active():` around the
complete optimizer update. The existing no-sync, autocast and row scopes
stay in place. The adapter scopes two instance methods to a single row
and restores them on exit. Discard a failed session. Never mix this with
another interception of the same methods.

1. Build the usual shifted embedding and immutable causal attention layout.
   The normal state reader, teacher, encoder, global page search and alignment
   computation still participate in autograd. Only lexical retrieval with
   no gain supervision can omit the unused last-layer routing anchor.
2. Run the fixed decoder forward without its internal autograd tape. Keep
   independent detached hidden states and attention mass for each segment.
   The hidden buffers occupy 320 MiB per 131K row at width 640 in FP32.
   This figure excludes alignment, graph pools and gradients.
3. Let the existing non-reentrant segment checkpoint rebuild the
   differentiable inputs during backward. Replay downstream alignment,
   target selection, vocabulary and pointer loss from the saved hidden
   output. Each cache entry is consumed once, within its own row. Layout
   construction and the shifted prefix are rebuilt on both visits.
4. Supply the complete hidden derivative to the captured decoder VJP.
   It recalculates the layers from the reconstructed inputs. Return fresh
   derivatives for the shifted hidden state, the linear state, retrieved
   keys and values, and each original parameter in registration order.
   DDP sees those original parameters. The detached aliases used inside
   the graph never accumulate into DDP buckets. Check versions,
   addresses and visit counts before accepting a row.

The memory point makes an explicit trade. A row retains one final decoder
output per segment to avoid a third layer evaluation. It retains no
per-layer activations between graph calls. Staging copies, allocating
caller-owned results and returning many derivative edges all take time.
No speed estimate follows from multiplying isolated measurements.

## Verify

Use one thread and hidden GPUs in the project environment from
`experiments/icml2027`.

```sh
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../..:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest discover -s replay_row/tests -v
```

The single-process test compares statistics, all accumulated gradients
after each row, clipping, weights, and AdamW state on two successive
updates. It includes plain and sparsely labeled rows, as well as
failure cleanup and incompatible model checks. It does not execute
CUDA graph capture or distributed reduction. A separate paired
distributed restart study must precede hardware timing. These generated
checks earn zero training credit.
