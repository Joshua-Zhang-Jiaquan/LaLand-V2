"""Reject incomplete or wrongly attributed inputs before any estimand is evaluated."""

import unittest
from copy import deepcopy
from unittest.mock import patch
from pathlib import Path

from fixed_131.__main__ import checks, replay, validate_pair


def approvals(stop):
    return dict(
        arm="F2",
        through=stop,
        passed=True,
        chain="a" * 64,
        gates=[
            dict(step=s, width=w, primary=True, passed=True, probe_131072=probe)
            for s, w, probe in (
                (8834, 16384, None),
                (10882, 65536, True),
                (11394, 131072, None),
                (11650, 262144, True),
            )
            if s <= stop
        ],
    )


class Review(unittest.TestCase):
    def test_both_additional_probes(self):
        for stop in (11394, 11650):
            source = approvals(stop)
            self.assertEqual(checks(source, "F2", stop), source["chain"])
            with self.assertRaises(ValueError):
                checks(source, "F1", stop)
            for idx in range(len(source["gates"])):
                for field in ("primary", "width", "probe_131072", "passed"):
                    changed = deepcopy(source)
                    row = changed["gates"][idx]
                    row[field] = None if row[field] is not None else True
                    with (
                        self.subTest(stop=stop, idx=idx, field=field),
                        self.assertRaises(ValueError),
                    ):
                        checks(changed, "F2", stop)

    def test_refuse_missing_or_reused_witnesses(self):
        for pins in ([], ["f" * 64] * 16, ["2" * 64] * 24):
            with self.assertRaises(ValueError):
                replay(Path("unused"), Path("unused"), 11394, pins)

    def test_extra_has_its_own_scores_but_same_ordinary_panel(self):
        extra = dict.fromkeys(
            (
                "world",
                "protocol",
                "split",
                "panel",
                "tokenizer",
                "decoder",
                "region_metric",
                "retrieve",
                "metrics",
                "causal",
                "first",
                "denoise",
            ),
            1,
        )
        extra.update(span=131072, rows=[1], constructed=[2], trials=[3])
        primary = dict(
            extra, span=65536, constructed=[4], trials=[5], hours=10, promotion=True
        )
        with patch("fixed_131.__main__.gates._original") as validate:
            validate_pair(primary, extra, 65536)
            self.assertEqual(validate.call_count, 2)
            self.assertIs(
                validate.call_args_list[0].args[2], validate.call_args_list[1].args[2]
            )
            for field in (
                "world",
                "rows",
                "metrics",
                "first",
                "split",
                "panel",
                "span",
                "decoder",
                "hours",
                "promotion",
            ):
                with self.subTest(field=field), self.assertRaises(ValueError):
                    validate_pair(primary, dict(extra, **{field: 9}), 65536)
