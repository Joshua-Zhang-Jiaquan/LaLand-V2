"""All checks use invented clocks and process handles. No subprocess is launched."""

import signal
import subprocess
from unittest import TestCase, mock

from generated_device import entry


class TestSupervisor(TestCase):
    def test_launch_deadline(self):
        with mock.patch.object(entry, "time_ns", return_value=16_000_000_000), \
                mock.patch.object(entry, "launch_environment", return_value={}), \
                mock.patch.object(entry.subprocess, "Popen") as start:
            child = start.return_value
            child.wait.return_value = 0
            entry.supervise(["test"], "work", None, 1_000_000_000, 30)
            child.wait.assert_called_once_with(timeout=1665.0)
            child.terminate.assert_not_called()
            child.wait.return_value = 1
            with self.assertRaises(ValueError):
                entry.supervise(["test"], "work", None, 1_000_000_000, 120)
            with self.assertRaises(ValueError):
                entry.supervise(["test"], "work", None, 17_000_000_000, 30)
            self.assertEqual(start.call_count, 2)

    def test_expired(self):
        with mock.patch.object(entry, "time_ns", return_value=2_000_000_000_000), \
                mock.patch.object(entry.subprocess, "Popen") as start:
            with self.assertRaises(ValueError):
                entry.supervise(["test"], "work", None, 1_000_000_000, 30)
            start.assert_not_called()

    def test_elastic_timeout_does_not_restart(self):
        expired = subprocess.TimeoutExpired(["test"], 10)
        for force in (False, True):
            with self.subTest(force=force), \
                    mock.patch.object(entry, "time_ns", return_value=16_000_000_000), \
                    mock.patch.object(entry, "launch_environment", return_value={}), \
                    mock.patch.object(entry.subprocess, "Popen") as start:
                child = start.return_value
                child.wait.side_effect = [expired, expired, -9] if force else [expired, -15]
                with self.assertRaises(TimeoutError):
                    entry.supervise(["test"], "work", None, 1_000_000_000, 30)
                self.assertEqual(start.call_count, 1)
                child.terminate.assert_called_once_with()
                self.assertEqual(child.kill.call_count, int(force))

    def test_rank_alarm(self):
        with mock.patch.object(entry, "time_ns", return_value=16_000_000_000), \
                mock.patch.object(entry.signal, "getsignal", return_value=signal.SIG_DFL), \
                mock.patch.object(entry.signal, "getitimer", return_value=(0., 0.)) as active, \
                mock.patch.object(entry.signal, "setitimer") as alarm:
            entry.arm_rank(1_000_000_000, 120)
            alarm.assert_called_once_with(signal.ITIMER_REAL, 7110.0)
            active.return_value = (5., 0.)
            with self.assertRaises(ValueError):
                entry.arm_rank(1_000_000_000, 30)
            self.assertEqual(alarm.call_count, 1)
