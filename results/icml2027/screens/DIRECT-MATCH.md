# Recovering single keys after the joint gate declines

**The singleton rule recovered 39 of 40 original keys**, up from 4 with the joint gate. After evidence removal all methods recovered zero. The change in net recovery was +87.5 percentage points with a paired 95% interval of [+77.5, +97.5]. It left the exact outcomes of all 512 linked questions unchanged. This result reuses a known S17 development panel. The test cannot demonstrate transfer to unseen keys, longer distances or other training runs.

[Design](../../../experiments/icml2027/direct_match/DESIGN.md) · [Methods and reproduction](../../../experiments/icml2027/direct_match/README.md) · [Paired results](direct-match-generation.json) · [Parent](JOINT.md) · [Synthetic limitations](../../../experiments/icml2027/direct_match/SYNTHETIC.md)

## Decision

Keep the protected mixture if the existing lookup accepts. On a decline, keep the original lexical page pair. Permit the existing half-strength lexical mixture when a unique longest match with the visible page contains at least four distinct adjacent pairs and the next four IDs agree with the frozen pointer. This is the local rule. The primary singleton policy additionally requires every matching bigram bucket to occur on just one historical page. The visible page is excluded from those counts.

## Four-ID exact recovery

| Presentations | Lexical neural | Joint | Local | Singleton |
|---|---:|---:|---:|---:|
| Original, 40 | 4 | 4 | 40 | 39 |
| Removed, 40 | 0 | 0 | 0 | 0 |
| Original minus removed, English, 20 | 1 | 1 | 20 | 20 |
| Original minus removed, Chinese, 20 | 3 | 3 | 20 | 19 |
| Moved source, 40 | 0 | 0 | 40 | 38 |
| Earlier query, 40 | 4 | 4 | 40 | 39 |
| Unrelated update, 40 | 2 | 2 | 40 | 33 |
| Latest value, 40 | 4 | 31 | 31 | 31 |

These six presentations reuse the same 40 key cases. Singleton improved English net recovery by 95 points [85, 100] and Chinese by 80 [60, 95] against joint. The local rule retained an additional original key, two shifted sources and seven unrelated updates over singleton. Both inherited the latest-value failure on nine cases. This comparison does not make the local rule eligible to replace the registered primary.

## Linked questions at 16K

| Metric | Lexical neural | Joint | Local | Singleton |
|---|---:|---:|---:|---:|
| Exact, 512 | 235 | 301 | 303 | 301 |
| First ID, 512 | 325 | 388 | 384 | 388 |
| Span, 128 | 122 | 122 | 123 | 122 |
| Related, 128 | 0 | 64 | 64 | 64 |
| Math, 128 | 0 | 0 | 0 | 0 |
| Update, 128 | 113 | 115 | 116 | 115 |
| Causal answer NLL, nats per token | 3.021955 | 1.906867 | 1.986670 | 1.910666 |

The singleton rule activated on six additional linked questions. Mean linked answer NLL increased by 0.003799 nats [−0.002469, +0.012095] relative to joint. The local fallback activated 84 times and gained two exact answers but lost four first-ID matches overall. Neither policy solved any math question. Exact copying and general reasoning remain different capabilities.

## Work, checks and limitations

The protected decision accepted 144 of 512 linked and 30 of 240 single-key presentations. A literal implementation of the additional guard requests a lexical pointer on each of the 578 declines. In 155 of them the lexical companion differs from the protected companion. The singleton check adds 573 frequency probes on linked questions and 1,136 on single-key presentations. The two neural pages are fixed by the original joint decision. The counts exclude the overhead of audit replays.

Both CPU evaluations independently reconstructed all fallback decisions. They selected whole outcomes from the same authenticated lexical and protected BF16 records. They produced identical aggregate SHA-256 `ecd54d6e1bd086657171eeca79881f8160753c6ace9c3f12c184ba7c92050b31`. An [independent calculation](../../../experiments/icml2027/direct_results/README.md) reproduced the primary interval using the exact empirical distribution of paired changes. Each of 10,000 draws resampled whole key cases within language or whole documents within the eight linked strata. There are 32 linked documents, each with 16 questions. These intervals describe this development sample and omit seed variability and the effect of choosing the experiment after seeing earlier results.

**Ordinary language is still under review.** [Two independent inventories](../../../experiments/icml2027/direct_blocks/README.md) of 2,048 blocks per length counted ten additional singleton activations at 4K and five at 16K. Each of these uses a fixed lexical neural route and can mix at most half the original probability on each of four positions. Thus the extra penalty on each affected block is at most 4 ln(2) nats in exact arithmetic. Adding the [prior joint penalties](joint-text.json) gives ceilings of 0.000466 and 0.000212 nats per token on these particular panels, rounded upward. These panel bounds do not measure the actual losses or establish population limits. The local comparison requires full scoring too. The exploratory decision awaits the prescribed paired replays at both lengths.
