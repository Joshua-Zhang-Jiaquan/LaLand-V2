"""Manufactured targets and mutation controls for the packed replay."""

from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from copy_path import analysis
from short_reader_262 import index
from suffix_packed import Library, binding, replay


class Check(TestCase):
    @classmethod
    def setUpClass(cls):
        home = TemporaryDirectory()
        cls.addClassCleanup(home.cleanup)
        cls.lib = Library(binding(home.name))

    def test_prefix_order_and_repeated_keys(self):
        counts = replay.empty()
        x = np.arange(4096, dtype="<u4") % 17
        a = replay._batch(x, self.lib, counts)
        self.assertEqual(
            counts,
            dict(histories=1, queries=256, active=256, postings=1024, appends=4096),
        )
        y = x.copy()
        y[-128:] = 999
        b = replay._batch(y, self.lib, counts)
        self.assertEqual(a[:129], b[:129])
        self.assertNotEqual(a[129], b[129])

    def test_private_binding_does_not_replace_the_original(self):
        observed = replay.empty()
        before = index._rows
        func = replay.score_function(self.lib, observed)
        self.assertIs(func.__code__, analysis.score.__code__)
        self.assertIsNot(func.__globals__["index"]._rows, before)
        self.assertIs(index._rows, before)
        self.assertIs(analysis.score.__globals__["index"], index)

    def test_catch_reference_mismatch_before_reporting(self):
        x = np.arange(4096, dtype="<u4") % 17
        counts = replay.empty()
        with patch.object(index, "_rows", return_value=[()] * 256):
            with self.assertRaisesRegex(ValueError, "packed posting"):
                replay._batch(x, self.lib, counts)
        self.assertEqual(counts, replay.empty())

    def test_published_source_is_pinned(self):
        self.assertIn("binding.cpp", replay.identity())
        with self.assertRaises(ValueError):
            replay._batch(np.array([7] * 2048), self.lib, replay.empty())
