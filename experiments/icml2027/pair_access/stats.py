"""Case-free scores from canonical logits. No vocabulary filtering."""

from itertools import combinations
from math import exp, fsum, isfinite, log

from equality_probe.design import LABELS
from . import V, need


def _score(z, label):
    need(len(z) == V and all(type(x) is float and isfinite(x) for x in z), "invalid logits")
    answer = max(range(V), key=z.__getitem__)
    peak = z[answer]
    loss = peak - z[label] + log(fsum(exp(x - peak) for x in z))
    need(isfinite(loss), "invalid vocabulary loss")
    other = LABELS[1] if label == LABELS[0] else LABELS[0]
    return answer, answer == label, z[label] > z[other], loss


def summarize(groups, *, binding):
    """Groups of [1 or 4 questions][4 assignments in queried-bit order][96 logits]."""
    need(type(binding) is bool, "expected binding flag")
    layouts = complete = strict = questions = archives = right = signs = 0
    losses = []
    changes = {key: dict(edges=0, changed=0, both_correct=0) for key in ("single", "double")}
    for group in groups:
        need(len(group) == (4 if binding else 1), "wrong number of questions")
        layouts += 1
        rows = []
        for question in group:
            need(len(question) == 4, "expected four assignments")
            row = [_score(z, y) for z, y in zip(question, LABELS, strict=True)]
            rows.append(row)
            questions += all(cell[1] for cell in row)
            for _, correct, positive, loss in row:
                right += correct
                signs += positive
                losses.append(loss)
        complete += all(x[1] for row in rows for x in row)
        strict += all(x[2] for row in rows for x in row)
        if binding:
            for ab in range(4):
                # binding.panel orders rows by the bits requested in question k.
                fixed = [rows[k][ab ^ k] for k in range(4)]
                archives += all(x[1] for x in fixed)
                for i, j in combinations(range(4), 2):
                    key = "double" if i ^ j == 3 else "single"
                    counts = changes[key]
                    counts["edges"] += 1
                    counts["changed"] += fixed[i][0] != fixed[j][0]
                    counts["both_correct"] += fixed[i][1] and fixed[j][1]
    need(layouts > 0, "empty panel")
    n = len(losses)
    result = dict(rows=n, correct=right, accuracy=right/n, nll=fsum(losses)/n,
                  groups=layouts, complete=complete, strict=signs, complete_strict=strict)
    if binding:
        result.update(fixed_question=questions, fixed_archive=archives,
                      sets=4*layouts, name_changes=changes)
    return result
