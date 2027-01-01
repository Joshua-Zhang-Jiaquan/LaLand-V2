"""Run the frozen independent posting tests against the delayed build as well."""

from unittest import TestCase
from unittest.mock import patch
from pathlib import Path

from suffix_packed import delayed
from suffix_packed.tests import test_oracle as controls


class Delayed(controls.Packed):
    @classmethod
    def setUpClass(cls):
        with patch("suffix_packed.binding", delayed.binding):
            super().setUpClass()


class Changes(TestCase):
    def test_only_the_prune_call_changes(self):
        original = (Path(delayed.__file__).parent / "index.hpp").read_bytes()
        self.assertEqual(delayed.source(False), original)
        self.assertEqual(original.replace(delayed.REMOVE, b""), delayed.source(True))
        for data in (b"", delayed.REMOVE * 2):
            with self.assertRaises(ValueError):
                delayed.change(data, delayed.REMOVE, b"")

    def test_rare_lookups_and_overlap(self):
        for mode in (False, True):
            self.assertEqual(delayed.probe(mode), delayed.expected(mode))
