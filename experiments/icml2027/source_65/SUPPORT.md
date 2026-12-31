# Secondary breakdown by literal repetition

After locking the 110 members and before reading the selected tokens, define two descriptive flags per scored 32-token block on the original text. These diagnostics use targets only during analysis. They must not influence case selection, model input, inference, or the primary estimates.

1. Does the complete 32-token continuation occur at an earlier, nonoverlapping position in its original 65K input? Search strictly before this block begins. Earlier teacher-forced blocks are visible.
2. Do the previous eight tokens and first eight target tokens appear together earlier in the input? Require the earlier occurrence to end before the beginning of the current eight-token cue.

Use exact token alignment. Classify the most recent occurrence by whether its start is inside the fixed final 4K crop, only inside the final 16K crop, further away, or absent. The first definition with the 32-token string is the prespecified secondary breakdown for block-level mean loss differences. Give counts for the second definition separately. Include every scored block. No decoding choice may read a flag.

Publish pooled block means and distinct supporting parent counts for each nonempty stratum. No additional hypothesis tests or conclusions about the presence or absence of reasoning. This is descriptive evidence of repetition opportunity. Even a continuation absent verbatim may be predictable by shorter repeats, formatting, or local information. A remote occurrence does not prove that the model used it.
