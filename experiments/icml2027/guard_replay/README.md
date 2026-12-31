# How often does distant history help?

[Study design](DESIGN.md) · [Training diagnostic at 10,882](evidence/step-10882.json) · [One-index reader](../history_guard/README.md) · [Paired calculations](../guard_stats/__init__.py) · [Greedy implementation check](../guard_greedy/README.md)

We reserved about 84% of initial probability for the buffered predictor. We split the rest between the full and strictly filtered alternatives. Each prediction uses an ordered sparse lookup and past outcomes only. This bounds excess loss over the buffered predictor by a quarter bit **over a whole continuation**, giving at most 0.000677 nats per target over 256 targets. The bound also applies cumulatively at shorter prefixes. It allows an individual prediction to be much worse.

## After 131K training

**The measured gain over the buffered cache, exchange penalty and harm reduction all passed the registered joint check.** This result comes from the reused 36 reciprocal training pairs. It does not establish a gain from splitting the distant probability between two types of matching. Both the neural scores and pointwise inputs stay fixed as the cache changes.

| Loss reduction, nats per target | 65K neural input [95% interval] | 131K neural input [95% interval] |
|---|---:|---:|
| Buffered minus guarded | +0.007561 [+0.001907, +0.014817] | +0.007270 [+0.001910, +0.014149] |
| Guarded with exchanged text minus intact | +0.007618 [+0.001976, +0.014867] | +0.007329 [+0.001966, +0.014216] |
| Reduction in clipped average harm | +0.000844 [+0.000651, +0.001044] | +0.000845 [+0.000651, +0.001046] |
| Same budget, full only minus guarded | −0.000190 [−0.000407, −0.000001] | −0.000188 [−0.000406, +0.000001] |

The [step 11,394 report](evidence/step-11394.json) shows 44 of 72 recipients lost against buffered history on the 65K neural base. The worst increase was 0.000652 nats per target across a complete 256-target continuation. The earlier equal-prior mixture lost on 46 with a maximum of 0.002705. Clipping at zero and averaging over all 72 recipients measures the magnitude of losses, independently of win rate. The matched-budget full alternative had a slight edge on the primary comparison. The upper limit was very close to zero. Do not attribute the guarded gain to combining full and filtered matching.

Two complete replays reproduced the paired result and earlier record. The gain over the buffer changed by −0.000396 [−0.001156, +0.000228] during training. See the [concentration analysis](../guard_risk/README.md) before interpreting the mean.

## Before 131K training

At step 10,882 we held F2's 65,536-position neural scores fixed. On the same 72 recipients, the new rule cut the average cost of harmful predictions by 82% relative to the equal-prior full policy. It reduced the count of recipients hurt from 45 to 44. The reduction in average cost was 0.000830 [0.000633, 0.001033] nats per target. We average each recipient first and count improvements as zero in this harm statistic.

| Cache policy | Mean gain over buffer | Recipients hurt | Mean harm | Largest harm |
|---|---:|---:|---:|---:|
| Half buffered, half full | 0.008035 | 45 / 72 | 0.001010 | 0.002705 |
| Half buffered, half filtered | 0.004785 | 24 / 72 | 0.000448 | 0.002587 |
| Buffered with both alternatives | 0.007957 | 44 / 72 | 0.000180 | 0.000643 |

The mean gain over the buffered predictor was 0.007957 [0.002034, 0.015614] nats per target. Across reciprocal pairs the rule helped 11, hurt 23 and tied on two. Removing any single pair leaves the mean positive. Replacing the distant history with a same-language partner's history raised loss by 0.008015 [0.002087, 0.015671].

The **simpler full-only alternative** with the same quarter-bit budget achieved lower loss by 0.000183 [0.000006, 0.000383]. Splitting the distant allocation between full and filtered matches has no demonstrated advantage. The gain over the original equal-prior full policy was −0.000078 [−0.000749, +0.000537].

The [paired study](DESIGN.md) uses the original 33 mathematics pairs and three English pairs. The 95% intervals are pointwise, based on 10,000 draws within domain. The panel was reused to develop the policy. These training diagnostics cannot support claims about unseen documents or balanced multilingual performance. The primary result appears above.

## Verification

Two separate replays checked the archive, positional order and both earlier analyses before accepting the scores. All four predictor paths used the same ordered postings. A second calculation rebuilt the causal conditional probabilities and the cumulative likelihoods at every prefix. On the 65K reader the largest prefix identity error was below 3 × 10⁻¹⁴ nats.

From `experiments/icml2027` use the [historical environment](../historical_reader/README.md) with the authenticated local inputs. The script does not run new inference.

~~~sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
python -B -c 'from historical_reader import launch; import sys; launch(["-m","guard_replay.run",*sys.argv[1:]])' \
  --root "$ROUND" --pilot "$PILOT" --archive "$ARCHIVE_10882" \
  --source "$SOURCE_SHA" --receipt "$CUMULATIVE_RECEIPT" \
  --cache aa89a9ac1e452ac072135a741cd8725804d246d2eadc48162390fd4c9073416f \
  --expected b5514910505b41f0f86214fed394144f8a8f78bb0bd9482d03feddce40a3f382 \
  --parent 659a2a076f2fb2b983dfec0836408149a399f9c5bc7edc45a15f50210b6c78bd \
  | cmp - guard_replay/evidence/step-10882.json
~~~

For step 11,394 supply both archives in chronological order, both source hashes and both terminal receipts. Use the corresponding verified cache, dual and strict report hashes. Only the later result can have a primary decision.
