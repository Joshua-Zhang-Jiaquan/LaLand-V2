# LaLand-V2 · Language modeling and long-context behavior

December 27, 2026 UTC · [Round 2 submission](ROUND2.md) · [Next round](PLAN.md) · [Evaluation code](../../experiments/hl-nex-pilot/context/README.md) · [Step-3,815 pilot](../hl-nex-milestone/FINAL.md)

**Keep L-only as the baseline.** Both frozen models processed 16K consecutive tokens with finite recurrent state. Average prediction loss improved slightly with longer history, largely on one QA document. The H/L archive retrieved zero of the requested pages in a small bilingual diagnostic. These results give no basis to scale iterative H/L or claim reliable 16K recall.

## Language modeling

The verified Nex-N3 checkpoints finished 2,000,158,720 input positions each. The original H100 BF16 comparison used 32 development windows, 165 documents and 130,876 active prediction targets. It scored each packed piece with fresh state. Only seven of the 196 scored pieces had 4,095 active targets. A document offset above 4K does not imply the model saw the earlier text.

| Metric | L-only | Iterative H/L |
|---|---:|---:|
| Active model parameters | 297.91M | 542.65M |
| English CE | 3.892110 | 3.892644 |
| Chinese CE | 4.325394 | 4.325039 |
| Math CE | 2.745675 | 2.746983 |
| QA text CE | 1.933181 | 1.932839 |
| Equal-domain mean CE | 3.224090 | 3.224376 |
| Geometric mean of domain perplexities | 25.131 | 25.138 |
| H100-hours after step 954 | 75.16 | 106.75 |

Lower is better. The [paired difference](../hl-nex-milestone/paired3815.json) in CE, L-only minus H/L, was −0.000286 with 95% interval [−0.000731, +0.000174]. This single-seed comparison cannot resolve a quality advantage. Perplexity here is the exponential of mean domain CE. At the L-only training budget, the best measured H/L CE within the ceiling was 3.404267. [Cost accounting](../hl-nex-milestone/FINAL.md) details the discrete budget comparison. Zero-shot QA accuracy, serving latency and Qwen performance remain unmeasured.

## Does extra history help predict the same words?

We ran [a fresh CPU FP32 evaluation](results.json) on both checkpoint pairs with no fine-tuning. The frozen store contained 1 English, 1 Chinese, 22 math and 16 QA eligible unmasked development documents of at least 16,384 tokens. We used the shortest eligible document per domain. Each condition predicts exactly the same final 256 tokens per document, for 1,024 predictions per model and length. The model processes consecutive 512-token chunks with state carried between them. The first scored token has 256, 3,840 or 16,128 preceding tokens. Compare these scores within this panel only.

| Input span | L-only CE | H/L CE | L-only minus H/L |
|---|---:|---:|---:|
| 512 | 3.576208 | 3.577046 | −0.000838 |
| 4,096 | 3.555267 | 3.555256 | +0.000011 |
| 16,384 | 3.550164 | 3.549730 | +0.000434 |

![Same-target CE improvement by domain. Both models gain most on QA and lose slightly on English.](context.svg)

The move from 4K to 16K reduced CE by 0.005103 for L-only and 0.005526 for H/L. The QA document accounts for 96.4% of the net H/L improvement. L-only scored better on each of the other three documents at 16K and led by 0.001306 CE when QA was omitted. There are too few independent documents for a general claim.

Disabling H's archive at 16K moved macro CE from 3.549730142 to 3.549730192, a change of about 0.00000005. That is near FP32 rounding scale. The intervention leaves both recurrent pathways active. Together with the [weak feedback measurement](../hl-nex-milestone/FEEDBACK.md), this gives little evidence that H's archive caused the longer-context improvement.

## Can the models recover explicit distant evidence?

[The retrieval diagnostic](recall.json) placed eight distinct key and continuation pairs within the first 4K tokens of one English stream and one Chinese stream. Each query was repeated at 4K and 16K, with and without inserted evidence. The requested pages were still within archive capacity. The output metric is greedy exact match on all four answer tokens.

| Nominal length | H/L top-four page hits | H/L exact | L-only exact | Exact after evidence removal, each arm |
|---|---:|---:|---:|---:|
| 4K | 0/16 | 0/16 | 0/16 | 0/16 |
| 16K | 0/16 | 0/16 | 0/16 | 0/16 |

The one correct first token for L-only at 16K also occurred once after evidence removal. There was no net improvement in first-token counts. H/L missed all requested pages even at 4K. Retrieval selection is therefore worth diagnosing alongside the feedback gate. Eight queries share a document per language, and the lengths reuse the same evidence. These correlated trials cannot establish a population rate or performance relative to chance. No 64K or larger evaluation or formal promotion test ran.

## Decision

[The proposed four-arm round](PLAN.md) starts by expanding independent bilingual development coverage, then tests direct planning with and without the archive against L-only and iterative H/L. It specifies 889,192,448 new training positions across all arms, subject to data, memory, checkpoint and budget checks. The [December 28 submission](ROUND2.md) covers the expanded evaluation and 4K phase. Confirmation and test remain sealed.
