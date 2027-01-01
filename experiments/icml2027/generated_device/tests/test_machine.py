"""Synthetic proc and cgroup trees. No real machine counters or accelerators."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from generated_device import machine


GIB = 1 << 30


class DeviceClass(TestCase):
    def test_qualified(self):
        api = SimpleNamespace(
            get_device_name=lambda d: "NVIDIA H100 80GB HBM3",
            get_device_properties=lambda d: SimpleNamespace(total_memory=80 * GIB),
            get_device_capability=lambda d: (9, 0),
            is_bf16_supported=lambda including_emulation: not including_emulation,
            get_allocator_backend=lambda: "native",
        )
        machine.qualified(0, api)
        for key, fn in (
            ("get_allocator_backend", lambda: "cudaMallocAsync"),
            ("get_device_name", lambda d: "NVIDIA H100 80GB HBM3 MIG 7g.80gb"),
            ("get_device_properties", lambda d: SimpleNamespace(total_memory=40 * GIB)),
            ("get_device_capability", lambda d: (8, 0)),
        ):
            with (
                patch.object(api, key, fn),
                self.assertRaisesRegex(ValueError, "full H100"),
            ):
                machine.qualified(0, api)


class HostCapacity(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        proc = self.root / "proc"
        (proc / "self").mkdir(parents=True)
        self.host = proc / "meminfo"
        self.group = proc / "self/cgroup"
        self.mounts = proc / "self/mountinfo"
        self.host.write_text(f"MemAvailable:   {128 * GIB // 1024} kB\n")
        self.group.write_text("0::/pod/task\n")
        self.disk = SimpleNamespace(free=50 * GIB)
        for mock in (
            patch.object(machine, "_PROC", proc),
            patch.object(machine.shutil, "disk_usage", return_value=self.disk),
        ):
            mock.start()
            self.addCleanup(mock.stop)

    def mount(self, name="memory mount", root="/", *, v1=False):
        folder = self.root / name
        folder.mkdir()
        kind = "cgroup cgroup rw,cpuset,memory" if v1 else "cgroup2 cgroup rw"
        path = str(folder).replace(" ", r"\040")
        with self.mounts.open("a") as f:
            f.write(f"17 0 0:1 {root} {path} rw shared:32 - {kind}\n")
        return folder

    @staticmethod
    def controls(folder, cap="max", usage=0, *, member=False, v1=False):
        folder.mkdir(parents=True, exist_ok=True)
        limit = "memory.limit_in_bytes" if v1 else "memory.max"
        used = "memory.usage_in_bytes" if v1 else "memory.current"
        (folder / limit).write_text(f"{cap}\n")
        (folder / used).write_text(f"{usage}\n")
        (folder / "cgroup.procs").write_text(f"{os.getpid()}\n" if member else "")

    def test_parent_siblings_count_even_with_unlimited_leaf(self):
        root = self.mount()
        (root / "cgroup.controllers").write_text("cpu memory\n")
        self.controls(root / "pod", 96 * GIB, 32 * GIB)
        self.controls(root / "pod/task", member=True)
        self.assertEqual(machine._available(), 64 * GIB)
        machine.capacity()
        (root / "pod/memory.current").write_text(str(32 * GIB + 1))
        with self.assertRaisesRegex(ValueError, "host memory"):
            machine.capacity()

    def test_legacy_hybrid_uses_v1_subtree_and_mounted_root(self):
        self.group.write_text("9:cpuset,memory:/pod/task\n0::/other\n")
        self.mount("unified")
        base = self.mount(root="/pod", v1=True)
        self.controls(base, 90 * GIB, 50 * GIB, v1=True)
        self.controls(base / "task", 2**63 - 4096, 2 * GIB, member=True, v1=True)
        self.assertEqual(machine._available(), 40 * GIB)
        with self.assertRaisesRegex(ValueError, "host memory"):
            machine.capacity()

    def test_namespace_root_and_nested_worker(self):
        base = self.mount(root=r"/outside\040namespace")
        self.group.write_text("0::/\n")
        self.controls(base, 80 * GIB, 8 * GIB, member=True)
        self.assertEqual(machine._available(), 72 * GIB)
        self.group.write_text("0::/pod/task\n")
        self.controls(base, 80 * GIB, 9 * GIB)
        self.controls(base / "pod")
        self.controls(base / "pod/task", 60 * GIB, 3 * GIB, member=True)
        self.assertEqual(machine._available(), 57 * GIB)

    def test_wider_mount_reveals_more_restrictive_ancestor(self):
        narrow = self.mount("narrow", "/pod")
        broad = self.mount()
        for root in (broad / "pod", narrow):
            self.controls(root)
            self.controls(root / "task", member=True)
        self.controls(broad, 100 * GIB, 45 * GIB)
        self.assertEqual(machine._available(), 55 * GIB)

    def test_namespace_shadow_requires_real_membership(self):
        base = self.mount(root="/pod")
        self.controls(base)
        self.controls(base / "task", 120 * GIB)
        self.controls(base / "pod", 50 * GIB)
        self.controls(base / "pod/task", member=True)
        self.assertEqual(machine._available(), 50 * GIB)
        (base / "pod/task/cgroup.procs").write_text("")
        with self.assertRaisesRegex(ValueError, "locate"):
            machine.capacity()

    def test_no_local_controller_and_original_floors(self):
        root = self.mount()
        self.controls(root)
        self.controls(root / "pod")
        leaf = root / "pod/task"
        leaf.mkdir()
        (leaf / "cgroup.controllers").write_text("cpu\n")
        (leaf / "cgroup.procs").write_text(str(os.getpid()))
        self.host.write_text(f"MemAvailable: {64 * GIB // 1024} kB\n")
        machine.capacity()
        self.disk.free -= 1
        with self.assertRaisesRegex(ValueError, "scratch"):
            machine.capacity()
        self.disk.free += 1
        self.host.write_text(f"MemAvailable: {64 * GIB // 1024 - 1} kB\n")
        with self.assertRaisesRegex(ValueError, "host memory"):
            machine.capacity()
        (leaf / "cgroup.controllers").write_text("memory")
        with self.assertRaisesRegex(ValueError, "missing v2"):
            machine.capacity()

    def test_invalid_controls(self):
        root = self.mount()
        self.controls(root)
        self.controls(root / "pod")
        leaf = root / "pod/task"
        self.controls(leaf, member=True)
        for invalid in ("1.5", "-1", "", "maxx", "1e15"):
            (leaf / "memory.max").write_text(invalid)
            with self.subTest(invalid), self.assertRaisesRegex(ValueError, "counter"):
                machine.capacity()
        (leaf / "memory.current").unlink()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            machine.capacity()
        (leaf / "memory.current").symlink_to(root / "memory.current")
        with self.assertRaisesRegex(ValueError, "redirected"):
            machine.capacity()

    def test_reject_path_escapes(self):
        root = self.mount()
        self.controls(root)
        self.controls(root / "pod")
        (root / "pod/task").symlink_to(root)
        with self.assertRaisesRegex(ValueError, "redirected"):
            machine.capacity()
        for bad in ("pod/task", "/a/../pod", "/..", "/pod//task", "//pod/task"):
            self.group.write_text(f"0::{bad}\n")
            with self.subTest(bad), self.assertRaisesRegex(ValueError, "unsafe"):
                machine.capacity()
        self.group.write_text("0::/\n")
        for folder in ("/../pod", r"/\057outside"):
            self.mounts.write_text("")
            self.mount(name="bad" + str(len(folder)), root=folder)
            with (
                self.subTest(folder),
                self.assertRaisesRegex(ValueError, "unsafe|escape"),
            ):
                machine.capacity()
