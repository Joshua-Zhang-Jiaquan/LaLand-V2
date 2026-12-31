# How much of the relay task does a mechanical rule solve?

The [registered comparison](DESIGN.md) holds the adaptive two-page search and its admission test fixed. The continuation rule finds the same contiguous intermediate run on the second selected page and emits up to the next four tokens. It cannot cross a page boundary. The fixed-offset rule always emits tokens at zero-based positions 8–11 on that page. Its gated version applies exactly the same admission test as continuation.

Each rule sees only IDs before the prediction block. Answers, offsets of historical records and intermediate labels are excluded. Fixed-offset extraction deliberately exploits the original task layout. None of these controls uses a learned output head. All abstentions and partial emissions count as failures.

## Reused linked and ordinary development data

[Linked and text aggregate](evidence/linked-and-text.json) · [Frozen F2 readout](../cue_mixture/evidence/f2-linked.json)

| Method | Linked exact /128 | English /64 | Chinese /64 | Ordinary exact first four /1,888 |
|---|---:|---:|---:|---:|
| Mechanical continuation | 113 | 53 | 60 | 0 |
| Fixed offset | 120 | 56 | 64 | 19 |
| Fixed offset with admission | 113 | 53 | 60 | 1 |

The continuation and gated layout rule reproduced the exact same success set as F2's commitment readout on all 128 linked questions. Fixed offset gained seven and lost none. The task permits a layout shortcut. The agreement does not show that the network learned a relation. Of 1,888 ordinary blocks the cue activated on 12. Continuation produced nine complete and three partial strings. None matched the first target. These are exactness checks, with no probability or language-loss estimate for abstaining controls.

## Crossed links and displaced records

[The synthetic aggregate](evidence/synthetic.json) counts every main query. Each of 64 keys is also scored on both swap worlds, where the same prompt requires two different answers. The family, containing both keys, is the bootstrap unit.

| Mechanical rule | Main exact /128 | Both worlds correct /64 |
|---|---:|---:|
| Continuation | 68 | 28 |
| Fixed offset | 11 | 3 |
| Fixed offset with admission | 11 | 3 |

Against the fixed rule with the **same** trigger, continuation improved 25 paired cases and lost none. Its 39.06 percentage point increase has a stratified 95% interval of [28.13, 50.00]. Every one of the 28 pairs with adequate support and both triggers active was solved. Only 28 of 64 pairs satisfied that condition. Filtering to the successes would hide the main failure.

On the broken-link control, continuation issued 12 complete strings and copied a named conflict nine times out of 32 trials. On the ambiguous control it completed 20/32, including six conflicts. It abstained on all gap cases and all eight late-crowding cases. Following a matching span can be reliable **given correct routing** and still return a plausible wrong value on a broken link. Synthetic comparisons are exploratory and cannot establish better language modeling.

## Replay

Use the same single-thread environment as [the synthetic baseline](../relay_transfer/README.md). The linked run needs the original private F2 commitment receipt directory. The synthetic command uses the committed generator and no model.

```sh
python -B -m relay_literal.development --pilot "$PILOT" --root "$LINKED_OUTPUT"
python -B -m relay_literal.transfer
```

For a paired run, hash all symbolic decisions and verify the prior symbolic evidence before loading the neural report. Supply `--folder "$NEURAL_OUTPUT" --report "$NEURAL_REPORT" --expected "$REPORT_SHA"` to the second command. The comparison rejects changed addresses, triggers or incomplete neural evidence.
