# Recent partial matches can evict an older exact match

The retrieval index determined whether a direct reply remained available on a deliberate synthetic stress test. Reallocating one posting from single IDs to eight-ID phrases restored the page. Changing only the ranking left the failure intact. That distinction matters because a ranker cannot recover a page nobody nominated.

[Registered design](../../../experiments/icml2027/phrase_index/DESIGN.md) · [Implementation and replication](../../../experiments/icml2027/phrase_index/README.md) · [All 84 condition totals](phrase.json) · [Public arithmetic checks](../../../experiments/icml2027/phrase_results/report.py)

## Direct retrieval

Each condition has 720 layouts from **16** families. The short prefix has 4,064 tokens. The two 16,352-token prefixes insert the same 768 pages. Four pages of recent seven-ID partial matches replace 28 filler IDs only in the crowded condition. The underlying reply and query are identical within each triple.

| Posting layout | Ranking | Short | Neutral | Crowded | Correct four-ID proposal on crowded | Accepted correct |
|---|---|---:|---:|---:|---:|---:|
| Original | Weighted | 720 | 720 | 0 | 0 | 0 |
| Original | Exact first | 720 | 720 | 0 | 0 | 0 |
| Phrase | Weighted | 720 | 720 | 720 | 720 | 0 |
| Phrase | Exact first | 720 | 720 | 720 | 720 | 0 |

The three context columns count the correct page in the two lexical slots. The primary contrast gained 720 and lost zero. Every family gained all 45 layouts. The paired bootstrap interval therefore degenerates to [+100, +100] percentage points. It captures no uncertainty about different generators, key widths, languages or documents. The posting-only contrast was also +100 points, ranking alone zero, and their interaction zero. The phrase intervention retained all neutral direct successes. It qualifies for a **separate natural-data check**. This deliberately matches an eight-ID index to a known eight-ID key.

## Which failures remain?

| Crowded case, 720 each | Correct four-ID proposal with original weighted | With phrase weighted | With phrase and exact first |
|---|---:|---:|---:|
| Rival with stronger overlap | 0 | 640 | 640 |
| Updated reply | 0 | 720 | 720 |
| Older reply has extra matching fillers | 0 | 688 | 688 |
| Indirect, requires the alias and reply | 0 | 0 | 0 |

On the crowded rival condition, exact-first promoted the correct page from first in 0 queries to first in 640 under the phrase layout. The total number of correct proposals stayed at 640. On the older-reply condition, stale proposals fell from 720 to 32. Across both missing-evidence conditions, every method made 1,440 full unsupported proposals and the fixed gate accepted zero. Indeed **no crowded proposal passed this gate in any condition**. The selected neural route can still change if its lexical pages change. No generated answers were measured.

Neither lexical layout recovered both pages for any indirect query. The common protected search recovered both on 720/720 short and neutral layouts. The selector retained and correctly addressed both on 360 each. In the crowded case even the protected search recovered both on 0/720. The modified direct index did not fix the protected bridge. Replacing the bridge would require another experiment.

## Work and reproducibility

| Mean per crowded prefix | Original weighted | Phrase weighted | Phrase and exact first |
|---|---:|---:|---:|
| Direct plus bridge posting slots | 92.28 | 85.28 | 85.28 |
| Direct nominated pages | 4.73 | 5.71 | 5.71 |
| Staged page inputs including reranking | 13.33 | 14.31 | 14.31 |
| Direct bucket-page updates | 31,650 | 40,839 | 40,839 |
| Exact window comparisons | 0 | 0 | 462.71 |

Each arm gets the same 8 MiB of indexes and a separate 2 MiB archive. The phrase layout added about 29% more direct updates. Seven fewer probe slots do not establish a speed improvement. Temporary buffers and audit work are outside these logical counts. No accelerator was used.

The two runs produced identical [public records](phrase.json), including a digest of every prediction and posting sequence. SHA-256 `bb6fbaa13d726512b250dd55aa90aa4737762c501d999b6bf480165a86ac604e`. Both matched the prior short results by condition, source offset and query shift. The independent reverse scan verified every ordered direct slot. The original guarded bridge is a shared dependency. All 38 implementation tests and seven public verification tests passed. No training configuration or evaluation split changed.

The [separate natural-text follow-up](PHRASE-NATURAL.md) missed both criteria for a model replay. The original lexical layout stays in place.
