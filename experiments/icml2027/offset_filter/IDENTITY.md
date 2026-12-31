# When do the offset and uniform forecasts differ?

This concerns the growing, fixed-left-boundary histories from
[`collect`](../suffix_cache/engine.py) and the 256-step reset in [`score`](__init__.py).
It assumes neither evictions nor a frozen posting list during those scores.

Let W be the current longest-tied successor positions and n its size.
Both forecasts contain the same (1−C)Q. For n > 0 they differ exactly
when some successor token has **mean carried mass over its positions**
different from C/n. This follows by summing the offset weights per token
and comparing with the token count times C/n. An empty set, zero carry
or one distinct token gives equality. Scores on the observed token alone
cannot detect all changes.

## Why unequal weights are unusual

Define depth d(i) as the number of consecutive prior wins on the same
diagonal, starting with i−1 one step ago. It is zero after reset or if
i−1 did not win. A current winner has the last observed token at i−1
because even its shortest key matches four IDs. Thus a preceding winner
there necessarily got positive posterior mass. For positive depth,

```text
c_t(i) = 0.75 × [ (1−C_prev)/(2 n_prev) + c_prev(i−1) ] / p_prev(y_prev)
```

For zero depth the carry is zero. The positive slope and intercept are
shared by all continuations at each step. Induction gives identical
carry at equal depth and strictly increasing carry with depth in real
arithmetic. Floating point may merge close weights. The actual indicator
compares pooled sums of the represented weights exactly.

If depths differ, trace two unequal depths backward until one is zero
and the other positive. At that step the common best length is at least
five. A surviving predecessor matched m IDs, so the current length is
min(16, m+1). A missing predecessor also matched at least four IDs and
was eligible for the previous index. There are only two explanations.

1. **Posting cutoff.** The predecessor was older than all four previous
   postings. At least one of those four had to disagree with the observed
   token. Otherwise all four would advance to newer valid postings and
   exclude this current winner too. The mismatch may be a losing posting.
2. **Length clipping.** The predecessor was shortlisted but lost. Its
   match could catch up in one step only by growing from 15 to 16 while
   a prior 16 was clipped again. Both predecessors can predict the
   observed token correctly.

Below length 16, a surviving path has never clipped since it would stay
at 16. Only cutoffs can create unequal depths, always excluding older
predecessors. Continuing positions preserve their relative order. Hence
carry is nonincreasing from newest to oldest in this regime. At length
four all carry vanishes. Unequal depths can persist after the initiating
event, and even a split in successor IDs need not survive pooling.

## Concrete sequences

Each character is an ID. Records are oldest first with distinct padding.
The prefix ends at the query. Reveal the listed IDs starting at step zero
and compare forecasts immediately afterward. Read winners newest first.

| Records | Query | Reveal | Winners | Depths | Different? |
|---|---|---|---|---|---|
| abcdxA abcdxB abcdyC abcdyD | abcd | x | BA | 1,1 | No |
| abcdxA abcdxB abcdxC abcdxD abcdyE | abcd | x | DCBA | 1,1,1,0 | Yes |
| zabcdxA zabcdxB yabcdwC yabcdwD yabcdwE | zabcd | x | BA | 1,0 | Yes |
| zabcdxZA zabcdxZB yabcdwC yabcdwD yabcdwE | zabcd | xZ | BA | 2,1 | Yes |
| abcdefghijklmnopqA zbcdefghijklmnopqB | abcdefghijklmnop | q | BA | 0,1 | Yes |
| abcdxA abcdxB abcdxA abcdxB abcdyC abcdyD | abcd | x | BABA | 1,1,0,0 | No |

The first and third rows show that a preceding winner mismatch is neither
sufficient nor necessary. In row four both previous winners predicted Z.
Their different source weights were invisible until the successors split.
Row five favors the older source. In row six each token gets one carried
and one uncarried position, yielding identical pooled forecasts.

From `experiments/icml2027`, run `python -B -m offset_filter.identity` on
one CPU thread. [The check](identity.py) uses the actual index and scorer
plus rational posterior arithmetic at P(y) = 1/2. It also enumerates all
32 binary continuation masks in four five-record layouts. Of 128 final
forecasts 71 coincide and 57 differ, with 39 cutoff, 10 clipping and 8
combined witnesses. These are constructed examples with no empirical
frequency or language-quality interpretation.
