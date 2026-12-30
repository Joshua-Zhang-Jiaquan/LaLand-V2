# Perfect synthetic page recovery did not carry over to ordinary suffixes

**Decision. Retain the existing lexical layout.** The phrase postings gained nine hits and lost five across the 2,048 long-context queries. The paired change was +0.195 percentage points with a 95% interval of [−0.293, +0.830]. The interval includes zero. Coverage of the next four IDs also declined at both lengths. Both conditions for a language-model replay failed. No trial of this new posting scheme with a checkpoint or training job is warranted under the [registered rule](../../../experiments/icml2027/phrase_transfer/DESIGN.md).

[Full results](phrase-natural.json) · [CPU reproduction](../../../experiments/icml2027/phrase_transfer/README.md) · [Public checks](../../../experiments/icml2027/phrase_results/natural.py) · [Earlier synthetic finding](PHRASE.md)

## How often is the evidence present?

Each document from the same natural development panel contributes eight query positions. Each arm sees the same visible tokens and gets two lexical pages. We call a historical page eligible if **the last eight visible IDs followed by the next four true IDs** appear together within that page. The reader sees only the clean prefix. After retrieval, two independent searches use the four target IDs to grade the frozen choices.

| Development opportunities out of 2,048 | 4K | 16K |
|---|---:|---:|
| At least one page with the eight-ID key | 168 | 216 |
| Key leaves four slots on that page | 117 | 170 |
| Key and correct four-ID continuation | 63 | 105 |
| Correct continuation present before the last 4K | 0 | 79 |
| Both correct and conflicting continuations present | 5 | 20 |

The 79 distant opportunities include pages with a second match nearby. Only 42 of the 105 eligible long queries lacked a corresponding match in the shorter span. Context is paired within a document. All counts exclude the latest visible page and ignore sequences that cross page boundaries. The small fraction with a usable 12-ID repeat limits what this intervention can demonstrate.

## Candidate pairs and proposals

The first column of counts requires a full key and continuation on a single lexical page. The next columns show retained evidence after the selector, coverage of the first ID, and coverage of the contiguous four-ID continuation even without a matching key. Exact proposals come from the address reader. They can occur without a complete 12-ID repeat.

| Length and choice | Eligible hit | Retained | First ID | Four IDs | Correct proposal | Accepted / correct |
|---|---:|---:|---:|---:|---:|---:|
| 4K original, weighted | 43 | 38 | 888 | 144 | 35 | 1 / 0 |
| 4K original, exact first | 43 | 38 | 884 | 140 | 35 | 1 / 0 |
| 4K phrase, weighted | 44 | 40 | 883 | 142 | 37 | 1 / 0 |
| 4K phrase, exact first | 44 | 40 | 883 | 142 | 37 | 1 / 0 |
| 16K original, weighted | 65 | 53 | 897 | 164 | 50 | 0 / 0 |
| 16K original, exact first | 65 | 53 | 893 | 159 | 51 | 0 / 0 |
| 16K phrase, weighted | 69 | 59 | 896 | 163 | 55 | 1 / 0 |
| 16K phrase, exact first | 70 | 59 | 894 | 162 | 55 | 1 / 0 |

Conditioning on the 105 eligible 16K queries, the primary comparison was 69/105 versus 65/105. The improvement was +3.81 points [−6.02, +15.65]. The net four gains were concentrated in QA. Its count rose from 26 to 32, while English fell from 14 to 13, Chinese stayed at 10 and math fell from 15 to 14. For the broader four-ID measure, the primary arm gained eight and lost nine at 16K. At 4K it gained four and lost six. The frozen gate accepted no correct four-ID proposal. None of these counts is a generated model answer or a measure of causal loss.

## Resource tradeoff and checks

At 16K the weighted phrase layout changed the ordered pair on 183/2,048 queries. Compared with the original, average candidate pages declined from 21.52 to 16.59 and staged pages from 44.93 to 40.00. Average direct posting updates rose from 29,147 to 38,247 per freshly indexed prefix. The indexes use the same 8 MiB plus the raw archive. Prefill includes one insertion per indexed page, so repeated cold builds overstate incremental work. No timing claim follows.

The first CPU process stopped after reporting 80 of 128 batches and produced no aggregate. Two fresh complete processes used different append and selector batch boundaries. All 4,096 queries per arm, the joint output digest and aggregate results agreed byte for byte. The registered document bootstrap preserved eight queries within a document, sampled separately within the four domains, and used 10,000 draws. The primary interval was independently reconstructed. All 50 CPU tests and six public arithmetic tests passed. Aggregate SHA-256 `67274caa87f44aa7c33afa6636108585552612b5991b69e7f3ce6c5b70bf6b55`.
