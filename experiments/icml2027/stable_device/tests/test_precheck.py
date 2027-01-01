"""Keep completed operator checks if a later strict operation fails."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from stable_device import rank
from stable_device.tests.test_evidence import isolated


class TestIncremental(TestCase):
    def test_strict_failure(self):
        case = isolated()
        log = []
        dist = SimpleNamespace(get_world_size=lambda: 1, get_rank=lambda: 0)
        train = SimpleNamespace(gather=lambda x: [x])

        def earlier(device, report):
            report("vjp", case["vjp"])
            report("128", case["scans"]["128"])
            raise RuntimeError("unsupported operation")

        def append(*items, flush):
            self.assertTrue(flush)
            log.append(items[1])

        with patch.object(rank.diagnose, "precheck", earlier), patch("builtins.print", append):
            with self.assertRaisesRegex(RuntimeError, "unsupported operation"):
                rank._probes(None, train, dist, lambda dist, write: write())
        self.assertEqual(log, ["vjp", "128"])

    def test_unmodified(self):
        case = isolated()
        dist = SimpleNamespace(get_world_size=lambda: 8, get_rank=lambda: 4)
        train = SimpleNamespace(gather=lambda x: [x] * 8)

        def mirrors(device, report):
            report("vjp", case["vjp"])
            for key, row in case["scans"].items():
                report(key, row)
            return case

        with patch.object(rank.diagnose, "precheck", mirrors), patch("builtins.print") as log:
            data = rank._probes(None, train, dist, lambda dist, write: write())
        self.assertEqual(data, [case] * 8)
        self.assertEqual(log.call_count, 5)
