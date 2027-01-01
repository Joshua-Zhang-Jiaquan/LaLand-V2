"""Check the copied cell body without loading the model or tensor libraries."""

import ast
from pathlib import Path
from unittest import TestCase

ROOT = Path(__file__).resolve().parents[2]


def source(relative):
    return ast.parse((ROOT / relative).read_text())


class Source(TestCase):
    def test_only_clock_input_changes(self):
        upstream = source("architecture/refinement.py")
        cell, = [x for x in upstream.body if isinstance(x, ast.ClassDef) and x.name == "Cell"]
        raw, = [x for x in cell.body if isinstance(x, ast.FunctionDef) and x.name == "forward"]
        local = source("row_clock/__init__.py")
        copied, = [x for x in local.body if isinstance(x, ast.FunctionDef) and x.name == "_cell"]
        self.assertEqual([x.arg for x in copied.args.kwonlyargs], ["clock_input"])
        self.assertEqual([x.arg for x in raw.args.args], [x.arg for x in copied.args.args])
        original = ast.Module(body=raw.body, type_ignores=[])
        replacement = ast.Module(body=copied.body[1:], type_ignores=[])
        self.assertIsNotNone(ast.get_docstring(copied))
        time, = [
            x for x in ast.walk(original)
            if isinstance(x, ast.Assign) and ast.unparse(x.targets[0]) == "time"
        ]
        self.assertEqual(ast.unparse(time.value), "x.new_tensor([math.sin(angle), math.cos(angle)])")
        time.value = ast.parse("clock_input(x, angle)", mode="eval").body
        self.assertEqual(ast.dump(original), ast.dump(replacement))
