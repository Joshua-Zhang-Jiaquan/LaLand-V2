"""Exercise progress coordination without files or a process group."""

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from generated_device import machine


class TestFence(TestCase):
    def test_single_writer(self):
        for fail in (False, True):
            sent = []
            touched = []

            def write():
                touched.append(1)
                if fail:
                    raise OSError("failed write")

            for rank in range(8):
                def broadcast(row, src):
                    self.assertEqual(src, 0)
                    if rank == 0:
                        sent.extend(row)
                    else:
                        row[:] = sent
                group = SimpleNamespace(get_rank=lambda: rank, broadcast_object_list=broadcast)
                if fail:
                    with self.assertRaisesRegex(RuntimeError, "rank zero") as err:
                        machine.leader_write(group, write)
                    self.assertEqual(isinstance(err.exception.__cause__, OSError), rank == 0)
                else:
                    machine.leader_write(group, write)
            self.assertEqual(touched, [1])
            self.assertEqual(sent, [not fail])

    def test_no_acknowledgement(self):
        other = SimpleNamespace(get_rank=lambda: 3, broadcast_object_list=lambda row, src: None)
        with self.assertRaisesRegex(RuntimeError, "rank zero"):
            machine.leader_write(other, lambda: self.fail("wrong writer"))

    def test_host_only(self):
        with patch.object(machine, "_available", side_effect=[64 << 30, (64 << 30) - 1]), \
                patch.object(machine.shutil, "disk_usage", side_effect=AssertionError):
            machine.host_capacity()
            with self.assertRaisesRegex(ValueError, "host memory"):
                machine.host_capacity()
