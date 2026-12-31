"""Small arithmetic and source checks with no ML dependencies."""

import ast
from pathlib import Path
from unittest import TestCase

from decoder_layout import traffic

ROOT = Path(__file__).resolve().parents[2]


class Source(TestCase):
    def test_traffic(self):
        for width in [65536, 131072, 262144, 524288]:
            for arm in ["F1", "F2", "H1", "H2"]:
                counts = traffic(arm, width)
                self.assertEqual(counts["joint_mask_bytes_per_segment"], 1_638_400)
                self.assertEqual(counts["score_bytes_per_layer"], 13_107_200)
                gib = counts["forward_intermediate_bytes_removed"] / 2**30
                self.assertEqual(gib, (21.875 if arm[0] == "F" else 6.25) * width / 65536)
        for args in (("FF", 65536), ("F2", 16384), ("H2", 524288.0)):
            with self.assertRaises(ValueError):
                traffic(*args)

    def test_same_layer_after_explicit_edits(self):
        # Compare ASTs without executing newly generated code. Every statement
        # outside the four replacements must remain the original one.
        def layer(path):
            (node,) = (
                n
                for n in ast.parse((ROOT / path).read_text()).body
                if isinstance(n, ast.FunctionDef) and n.name == "causal_layer"
            )
            node.body.pop(0)  # docstring
            return node

        ref = layer("architecture/decoder.py")
        new = layer("decoder_layout/model.py")
        original = ast.unparse(ref)

        def replace_once(start, end, expected):
            nonlocal original
            self.assertEqual(original.count(start), 1)
            first = original.index(start)
            last = original.index(end, first)
            original = original[:first] + expected + original[last:]

        original = original.replace("state, rk, rv, ok, bg = bank", "state, rk, rv, shared = bank")
        replace_once(
            "idx = torch.arange", "g = block.gq", "log_c = log_c + shared.log_ratio\n        "
        )
        replace_once("present = (bg", "num = torch.where", "present = shared.present\n        ")
        replace_once(
            "triangle = ",
            "exact = F.softmax",
            "scores = scores.masked_fill(shared.blocked, -torch.inf)\n        ",
        )
        self.assertEqual(ast.dump(ast.parse(original).body[0]), ast.dump(new))
