# Serial F2 with learned bounded corrections

[Protocol](DESIGN.md) · [Prompt keys](../sketch_neural/README.md) · [Native probabilities](../sketch_native/README.md) · [Reader](../sketch_stream/README.md) · [Paired reduction](../sketch_service_report/stats.py)

The main cost question is whether the combined reader stays within the
project's 1.30× development budget once the **whole** CPU request runs.
Ordinary F2 can commit the neural prompt without computing every hidden
prediction. GR has to produce a key for each local prompt word. Its clock
includes that extra pass through the decoder as part of a single full
prefill. Neither path reuses another request's carry.

## The semantic reader missed the CPU budget

[Four-path results](TABLES.md) · [Aggregate measurements](summary.json) · [Paired implementation follow-up](../sketch_service_pair/DESIGN.md)

Preparing the prompt dominated the cost of the semantic reader. It took
8.189 seconds of median process CPU time before the first prediction,
compared with about 0.14 seconds for the other three readers. The first
pass builds 3,840 address keys. Each of the other readers can commit the
prompt without predicting those hidden states.

| Path | Median prefill, ms | Median through release, ms | Nats per token | Correct of 528 |
|---|---:|---:|---:|---:|
| N4 · native | 140 | 3,357 | 3.906674 | 180 |
| C16 · calibrated lexical copy | 142 | 3,439 | 3.560947 | 202 |
| GL · learned lexical lookup | 140 | 3,610 | 3.485236 | 202 |
| GR · lexical and semantic lookup | 8,189 | 11,767 | 3.465813 | 200 |

All four paths ran the original flat F2 at step 11,778. Each started
with a fresh 3,840-token neural prompt and accepted the same first 33
continuation IDs on each of 16 familiar documents. C16, GL and GR had
the full 16,128 prompt IDs for lexical access. Timing includes a block
commit and release, with one CPU thread and batch size one.

**Cost.** Median paired GR/N4 was 9.914 at eight tokens and 3.527 through
release. Against C16 the ratios were 9.666 and 3.469. All four upper
confidence limits exceeded 1.30. Zero of 16 requests met the threshold
in each comparison. These are medians of paired ratios, which can differ
from ratios of the time medians above.

**Language modeling.** GR reduced loss against native by 0.440862
nats per token [0.276068, 0.616564] and against calibrated copy by
0.095135 [0.057129, 0.137405]. The difference against GL was
0.019423 [−0.009713, 0.048975]. GL had two more greedy hits than
GR. That accuracy difference is also unresolved. These are descriptive
paired 95% intervals over this short, reused panel.

**Next comparison.** GL used 1.078 times native CPU time through
release, with a descriptive interval of [1.067, 1.097]. Keep GL as the
low-cost comparator. A faster index by itself leaves prompt key
production in the request. Test that implementation separately, then
check whether accumulating keys as the continuation arrives can preserve
useful information at lower startup cost.

## Integrity and scope

One shared-host memory interruption occurred while running the fourth
group. A guard ended the process before that group was saved. We checked
the first three complete groups and resumed at the fourth, repeating all
four paths in it. Both preparations used the identical compiled library
and weight layout. All 16 complete groups enter the estimates. No timing
was replaced after a group passed its checks.

The instrumented and ordinary neural emissions matched. Maximum
discrepancies were below 3.56 × 10⁻¹⁵ for the learned reader computations and
1.78 × 10⁻¹⁵ nats for loss and the calibrated reference. Two reductions
of the checked receipts agreed byte for byte. An independent calculation
using bootstrap multiplicities reproduced 678 statistics and all four
decisions. The aggregate retains both setups, timing cuts and clock
types. These CPU results provide no GPU throughput, generation-quality
or long-distance accuracy estimate.

## Generated checks

Run from `experiments/icml2027` on Linux with Python, NumPy and a C++17
compiler. The last two checks also need the repository's CPU PyTorch
environment. The first loop requires no neural checkpoint.

~~~sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
for module in sketch_service sketch_service_report sketch_neural sketch_native sketch_stream calibrated_latency query_latency
do
    python -B -m unittest discover -s "$module/tests" -v || exit 1
done
python -B -c 'from historical_reader import launch; launch(["-m","sketch_neural.tests.model_fixture","-v"])'
python -B -c 'from historical_reader import launch; launch(["-m","sketch_service.tests.model_fixture","-v"])'
~~~

The generated model has 32 hidden channels and 96 text IDs. The integrated
fixture pads hidden keys and the lookup view **after** native projection.
It leaves the trained geometry untouched. The model checks compare the
clean carry and all 256 active states with independent masked predictions.
One complete generated group also checks the four serial request paths
against the direct oracle. The independent report tests reconstruct
bootstrap intervals using frequency counts. No generated timing is a
trained reader result.

## Authorized development adapter

The caller must authenticate the fixed F2 weights, immutable model code,
domain order, prior aggregate, 16 input histories and frozen training
receipts. Supply a read-only uint32 array of 16,384 IDs per history. The
study order deliberately swaps pairs of domains on alternate slots.
Load by **index**, pass the **position** to the runner and authenticate the
index again when reopening the block. The caller also owns the process
CPU context and the one-thread BF16 setup described in the protocol.

~~~python
from contextlib import nullcontext
import torch
from dual_greedy.f2 import F2
from frozen_reader import prepared
from joint_postings import built
from sketch_lexical import Index as Lexical
from sketch_shared import Index as Shared
from sketch_service import Adapter, schedule
from sketch_service.oracle import audit, run
from sketch_service_report import summarize, render

# The net is evaluated with gradients disabled. Input checks happen outside timing.
adapter = Adapter()
with Lexical(16384), Shared(16384, 4096):
    pass  # compile before the first group
def plain():
    return nullcontext(F2(net))

blocks = []
with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
    with built() as lib, prepared(net) as pool:
        for pos, (domain, slot, index, order) in enumerate(schedule()):
            words = verified_rows[index]
            block = run(pos, words, plain, pool.reader, lib, adapter, transform, weights)
            assert (block["domain"], block["slot"], block["index"]) == (domain, slot, index)
            assert tuple(r["path"] for r in block["runs"]) == order
            audit(block, pos, words)
            blocks.append(block)
summary = summarize(blocks)
table = render(summary)
~~~

The example shows a single complete run. For recovery, bind each group to
the original row digest, code, checkpoint, transform, coefficients, clock
order, setup and all prior receipts. Record the preparation clocks and
layout outside the timed requests. Keep complete groups in private storage,
including raw decisions and control digests. On replay verify every group
against its source and rerun `audit` and `summarize`. Release only the
aggregate, preparation measurements, maximum discrepancies, code and
digests.

The untimed oracle compares the lexical, local lexical, provisional semantic,
revised semantic and combined predictions. It checks all four underlying
candidate feature matrices. The combined law stores a placeholder column,
so validating only that law would miss errors in constituent features.
No request uses an ID after the first 33 acceptances. Cases with a novel
last word and invalid values after the measured portion exercise this
boundary in the generated tests.
