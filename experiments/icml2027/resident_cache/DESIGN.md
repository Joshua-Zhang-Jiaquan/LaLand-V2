# One append buffer per key or value history

This synthetic CPU experiment addresses a memory question about the independent dense, sparse and hybrid controls. The serving protocol retains the original prompt and a block prefix while decoding. The live K/V set can therefore exceed the final cache payload. This experiment preserves each model's predictions and routing as a requirement. It changes only history storage.

## Candidate

Reserve a request-length storage on the first write to each layer's K or V. Write clean positions in order. Each returned history carries a private visible length. Earlier states can read their own prefix. When an older state is extended after a newer state has written beyond that prefix, allocate a fresh buffer and copy exactly the visible part before appending. Keep partial blocks, selected IDs, sparse router index, residual computations, block schedule, rankers and logits in the original code. Dense reads use a strided prefix and the same attention routine. Sparse reads use the native gather from a single visible prefix.

The capacity is fixed before the request. Early stops can strand most of the reserved space and forks can duplicate it. The caller is single threaded, borrows an unmodified standard control in evaluation mode, and may neither edit state nor access private storage. No training, checkpointing, cache release for production, scheduler work or accelerator measurement is part of this check.

## Checks

* Require identical selected pages, diagnostics, output IDs, returned logits and visible state on small CPU models, under FP32 and BF16 autocast, using identical calls and segmentation. Check teacher-forced prefixes, continuation and generation through the native evaluation interface. Include multiple rows, an incomplete block, causal isolation and two continuations from one old state. Preserve the earlier state on each branch.
* Record visible K/V separately from distinct live backing storage. Count a shared allocation only once across observed states. Record capacity, committed payload and bytes copied at a fork. Check the full-span prefill and a separate served prompt. Include the source states still held by the caller, block-local prediction and earlier-token history.
* Use generated short CPU inputs only. For larger contexts report integer accounting under explicit assumptions about layer geometry and cache dtype. Do not infer GPU capacity, kernels, speed, quality or long-range recall from these checks. The official one-card comparison still needs separately qualified executable code and hardware receipts.
