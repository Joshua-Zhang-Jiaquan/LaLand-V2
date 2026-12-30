"""Public invariants on tiny generated histories and paired-family totals."""

from collections import Counter
from unittest.mock import patch

import numpy as np
import pytest

from layout_transfer.panel import Label
from phrase_guard import reader, study
from posting_check.fixtures import Case


def sample():
    prefix = np.arange(16 * 8, dtype=np.int64).reshape(-1, 16)
    prefix[7, 3:11] = prefix[1, 1:9]
    prefix[4, :3] = prefix[1, 1:4]
    return prefix.reshape(-1)


def test_three_ids_do_not_make_a_full_match():
    prefix = sample()
    proposal, _ = reader.read(prefix)
    assert proposal.pair == (1, 4)
    assert proposal.alignment == (1, 1, 8, 3, (25, 26, 27, 28))
    assert proposal.verdict.accepts == (False, False, True, True, True)
    assert proposal.verdict.rows == proposal.verdict.two_pages == 0
    assert proposal.verdict.pair_pages == 1


def test_lookup_or_oracle_disagreement_stops_the_run():
    prefix = sample()
    with patch.object(reader.matching, "match", return_value=None):
        with pytest.raises(ValueError, match="alignment mismatch"):
            reader.read(prefix)
    with patch.object(reader.routes, "_rank", return_value=(4, 1)):
        with pytest.raises(ValueError, match="lexical lookup mismatch"):
            reader.read(prefix)
    wrong = reader.oracle.assess(prefix, 1, 1, 8)
    wrong["two"] = False
    with patch.object(reader.oracle, "assess", return_value=wrong):
        with pytest.raises(ValueError, match="bounded or original check mismatch"):
            reader.read(prefix)


def test_cannot_promote_a_duplicated_phrase():
    prefix = sample()
    wrong = reader.oracle.assess(prefix, 1, 1, 8)
    wrong["exact"] = False
    with patch.object(reader.oracle, "assess", return_value=wrong):
        with pytest.raises(ValueError, match="nonnested"):
            reader.read(prefix)


def test_abstention_has_denominator():
    prefix = np.arange(64, dtype=np.int64)
    row = Counter()
    label = Label("missing", 0, 0, (4, 5, 6, 7), (), (), (9, 10, 11, 12))
    study.score(prefix, label, row, None)
    assert row["cases"] == 1
    assert row["proposals"] == 0
    assert row["two_unsupported"] == row["max_two_pages"] == 0
    assert row["minimum_1"] == 0


def test_new_labels_change_only_scores():
    x = sample()
    baseline, _ = reader.read(x)
    a, b = Counter(), Counter()
    guessed = baseline.alignment[-1]
    label = Label("direct", 1, 5, guessed, (1,), (), ())
    study.score(x, label, a, Counter())
    absent = Label("missing_rival", 1, 5, (100, 101, 102, 103), (), (), guessed)
    study.score(x, absent, b, None)
    assert a["two_correct"] == b["two_unsupported"] == b["two_foil"] == 1
    assert a["two_accepted"] == b["two_accepted"] == 1
    assert b["two_correct"] == a["two_unsupported"] == 0
    assert reader.read(x)[0] == baseline


def test_all_replicates_use_45_interventions_per_family():
    rows = [Counter(cases=45, max_rows=i % 2, two_correct=45, one_correct=i) for i in range(16)]
    totals = study.total(rows)
    assert totals["max_rows"] == 1 and totals["cases"] == 720
    draws = np.stack((np.zeros(16, int), np.full(16, 15, int)))
    result = study.contrast(rows, "correct", draws)
    assert result["count"] == 600 and result["denominator"] == 720
    assert result["fraction"] == pytest.approx(5 / 6)
    assert result["ci95"] == pytest.approx([2 / 3 + 1 / 120, 1 - 1 / 120])
    rows[2]["cases"] -= 1
    with pytest.raises(ValueError):
        study.total(rows)


def test_no_second_pass_over_duplicate_generated_fixtures():
    case = Case("test", sample(), 1, 1, 8)
    with patch.object(study.fixtures, "cases", return_value=(case, case)):
        with pytest.raises(ValueError, match="duplicate fixture"):
            study.generated()
