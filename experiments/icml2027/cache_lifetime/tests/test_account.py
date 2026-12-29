import ast
from pathlib import Path
import unittest

from cache_lifetime.account import BLOCK, CHUNK, DECODE, GIB, PAGE, SHAPES, SPANS, account


class TestAccounting(unittest.TestCase):
    def test_public_shapes(self):
        # Read literal presets without importing the training or evaluation stack.
        root = Path(__file__).resolve().parents[2]

        def source(file):
            return ast.parse((root / file).read_text())

        dev = source("evaluation/development.py")
        caps = next(
            n for n in dev.body
            if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "CAPS"
        )
        self.assertEqual(SPANS, ast.literal_eval(caps.value))
        cfg = source("controls/config.py")
        cls = next(n for n in cfg.body if isinstance(n, ast.ClassDef) and n.name == "ModelConfig")
        defaults = {
            n.target.id: ast.literal_eval(n.value)
            for n in cls.body if isinstance(n, ast.AnnAssign)
        }
        large = next(
            n for n in ast.walk(cfg)
            if isinstance(n, ast.Call) and any(
                k.arg == "name" and getattr(k.value, "value", None) == "control1000"
                for k in n.keywords
            )
        )
        changes = {k.arg: ast.literal_eval(k.value) for k in large.keywords}
        for size, d in (("200m", defaults), ("1b", defaults | changes)):
            self.assertEqual(
                SHAPES[size], (d["layers"], d["kv_heads"], d["d_model"] // d["n_heads"])
            )
            self.assertEqual((BLOCK, PAGE), (d["block_size"], d["page_size"]))
        measure = next(
            n for n in source("evaluation/serving.py").body if getattr(n, "name", None) == "measure"
        )
        args = dict(zip([a.arg for a in measure.args.kwonlyargs], measure.args.kw_defaults))
        self.assertEqual(DECODE, ast.literal_eval(args["limit"]))
        commit = next(
            n for n in ast.walk(source("controls/network.py"))
            if isinstance(n, ast.FunctionDef) and n.name == "commit"
        )
        step = next(
            n for n in ast.walk(commit)
            if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "range"
        )
        self.assertEqual(CHUNK, ast.literal_eval(step.args[2]))

    def test_dense(self):
        for n in SPANS:
            q = n // 4096
            total = q * (q + 1) // 2 * 4096
            full, prompt, served, split = [
                account(n, "dense", path) for path in ("full", "prompt", "served", "split")
            ]
            self.assertEqual((full.calls, full.live), (q, 2 * n - 4096))
            self.assertEqual((prompt.final, prompt.live), (n - 256, 2 * n - 4352))
            self.assertEqual((served.calls, served.live), (q + 256, 4 * n - 289))
            self.assertEqual((split.calls, split.live), (q + 1, 2 * n - 256))
            self.assertEqual(full.history_cat, total - 4096)
            self.assertEqual(prompt.history_cat, full.history_cat - 256)
            self.assertEqual(served.history_cat - prompt.history_cat, 256 * n - 32640)
            self.assertEqual(split.history_cat, prompt.history_cat + n)
            for x in (full, prompt, served, split):
                self.assertEqual((x.clone_vectors, x.fresh_vectors), (4096, 4096))
                self.assertEqual(x.peak_at, x.final)

    def test_shared_pages(self):
        for n in SPANS:
            k = (n // 4096).bit_length() - 1
            full, prompt, served, split = [
                account(n, "sparse", path) for path in ("full", "prompt", "served", "split")
            ]
            self.assertEqual((full.live, full.history_cat), (2 * n - 4096, n * k))
            self.assertEqual((prompt.live, prompt.history_cat), (n - 256, n * (k - 2) + 8192))
            self.assertEqual((split.live, split.history_cat), (n, prompt.history_cat))
            self.assertEqual((served.live, served.history_cat), (n + 255, prompt.history_cat + 768))
            self.assertEqual((served.partial_cat, served.clone_vectors), (8 * 527, 16 * 496))
            self.assertEqual(served.fresh_vectors, 2 * (n - 256))
            paths = ("full", "prompt", "served", "split")
            for path, x in zip(paths, (full, prompt, served, split), strict=True):
                self.assertEqual(x.peak_at, x.final)
                self.assertEqual(x, account(n, "hybrid", path))

    def test_split_threshold(self):
        for n in SPANS:
            for tail in range(32, 4096, 32):
                x = account(n, "sparse", "split", split_tail=tail)
                self.assertEqual(x.live, n if tail < 2048 else 2 * n - tail)

    def test_served_capacity(self):
        for size, dense_limit, sparse_limit in (("200m", 262144, None), ("1b", 131072, 524288)):
            for family, limit in (("dense", dense_limit), ("sparse", sparse_limit)):
                for n in SPANS:
                    x = account(n, family, "served")
                    self.assertLess(x.amounts(size, 1)["peak_floor_bytes"], 80 * GIB)
                    self.assertEqual(
                        x.amounts(size, 8)["peak_floor_bytes"] > 80 * GIB,
                        limit is not None and n >= limit,
                    )

    def test_scale_and_capacity(self):
        for n in SPANS:
            for size, stride in (("200m", 14336), ("1b", 36864)):
                for batch in (1, 8):
                    unit = batch * stride
                    for family in ("dense", "sparse"):
                        x = account(n, family, "full").amounts(size, batch)
                        self.assertEqual(x["final_bytes"], n * unit)
                        self.assertEqual(x["peak_floor_bytes"], (2 * n - 4096) * unit)
                        limit = 524288 if size == "200m" else 262144
                        self.assertEqual(x["peak_floor_bytes"] > 80 * GIB, batch == 8 and n >= limit)
                        extra = 2048 if family == "dense" else n
                        allocated = x["allocation_floor_bytes"]
                        self.assertEqual(allocated - x["copy_floor_bytes"], extra * unit)
        sparse = account(524288, "hybrid", "full").amounts("200m", 8)
        self.assertEqual(sparse["copy_floor_bytes"], 392 * GIB)
        self.assertEqual(sparse["allocation_floor_bytes"], 448 * GIB)
        self.assertEqual(sparse["peak_floor_bytes"], 119789322240)

    def test_invalid_coordinates(self):
        cases = ((4096, "dense", "full"), (16384, "research", "served"), (65536, "dense", "eval"))
        for args in cases:
            with self.assertRaises(ValueError):
                account(*args)
        for tail in (0, 33, 4096):
            with self.assertRaises(ValueError):
                account(16384, "sparse", "split", split_tail=tail)
