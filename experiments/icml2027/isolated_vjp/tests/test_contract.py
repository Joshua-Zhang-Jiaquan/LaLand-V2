"""Pure Python checks for geometry, control flow and process setting lifetime."""
from collections import Counter
from contextlib import contextmanager
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import isolated_vjp as probe


class FakeRuntime:
    def __init__(self):
        self.flags = (True, True)
        self.backends = ["other"]
        self.nn = SimpleNamespace(attention=SimpleNamespace(
            SDPBackend=SimpleNamespace(MATH="math"), sdpa_kernel=self.kernel))

    def are_deterministic_algorithms_enabled(self):
        return self.flags[0]

    def is_deterministic_algorithms_warn_only_enabled(self):
        return self.flags[1]

    def use_deterministic_algorithms(self, enabled, *, warn_only):
        self.flags = enabled, warn_only

    @contextmanager
    def kernel(self, backends):
        saved = self.backends
        self.backends = backends
        try:
            yield
        finally:
            self.backends = saved


class Contract(unittest.TestCase):
    def test_actual_and_tiny_page_geometry(self):
        for blocks in (8, 128):
            for repeat in (False, True):
                ids = probe._addresses(blocks, repeat)
                self.assertEqual(len(ids), blocks)
                for j, (recent, a, b) in enumerate(ids):
                    self.assertEqual(recent, 2 * (blocks + j) - 1)
                    self.assertTrue(0 <= a < b < recent < 4 * blocks)
                counts = Counter(i for triple in ids for i in triple)
                expected = [1] * blocks + [blocks // 2] * 4 if repeat else [1] * (3 * blocks)
                self.assertEqual(sorted(counts.values()), expected)

    def test_settings_restored_after_error(self):
        torch = FakeRuntime()
        for mode in probe.MODES:
            with self.assertRaisesRegex(RuntimeError, "injected"):
                with probe._settings(torch, mode):
                    self.assertEqual(torch.flags, (mode.startswith("deterministic"), False))
                    self.assertEqual(torch.backends, ["math" if mode.endswith("math") else "other"])
                    raise RuntimeError("injected")
            self.assertEqual(torch.flags, (True, True))
            self.assertEqual(torch.backends, ["other"])

    def test_unsupported_modes_preserve_other_cells(self):
        torch = FakeRuntime()
        calls = []

        def sample(runtime, *_):
            calls.append(runtime.flags)
            if runtime.flags[0]:
                raise RuntimeError("deterministic operation needs CUBLAS_WORKSPACE_CONFIG")
            return "mock", dict(forward=0, backward=0)

        with patch.object(probe, "_sample", sample), patch.object(probe, "errors", return_value={}):
            results = probe._observe(torch, None, (1, 2, 3), None)
        self.assertEqual(calls.count((False, False)), 6)
        self.assertEqual(calls.count((True, False)), 2)
        self.assertEqual(results["deterministic"], dict(status="unsupported", reason="workspace"))
        self.assertEqual(results["math"]["status"], "ok")
        self.assertNotIn("vs_default", results["default"])
        self.assertEqual(torch.flags, (True, True))
        self.assertEqual(torch.backends, ["other"])

    def test_unrelated_failure_propagates(self):
        torch = FakeRuntime()
        with patch.object(probe, "_sample", side_effect=RuntimeError("allocator failure")):
            with self.assertRaisesRegex(RuntimeError, "allocator failure"):
                probe._observe(torch, None, (1,), None)
        self.assertEqual(torch.flags, (True, True))

    def test_math_mode_rejects_fused_dispatch(self):
        torch = FakeRuntime()
        sample = ("flash", dict(forward=0, backward=0))
        with patch.object(probe, "_sample", return_value=sample), \
                patch.object(probe, "errors", return_value={}):
            with self.assertRaisesRegex(RuntimeError, "fused SDPA"):
                probe._observe(torch, None, (1, 2, 3), None)
        self.assertEqual(torch.flags, (True, True))
        self.assertEqual(torch.backends, ["other"])
