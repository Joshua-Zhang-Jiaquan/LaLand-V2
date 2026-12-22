"""Family and exclusion keys for English and Chinese source records."""

import json
import re
import unicodedata

import ahocorasick

POLICY_VERSION = 2

PROBLEM = re.compile(
    r"^\s*(?:[#>*-]+\s*)?(?:problem|question|input|prompt|问题|题目|题干)\s*(?:\d+\s*)?[:：]\s*",
    re.I,
)
SOLUTION = re.compile(
    r"(?:^|\n|(?<=[?？.!。])\s+|[ \t]+(?=(?:answer|solution|output|答案|解答)\s*[:：]))"
    r"[ \t]*(?:[#>*-]+[ \t]*)?(?:solution|answer|output|response|proof|解析|解答|解题过程|答案|解|证明)"
    r"\s*(?:[:：]|(?=\n)|\*\*)",
    re.I,
)


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def problem_stem(text):
    """Strip explicit question labels and solution sections for matching only."""
    text = unicodedata.normalize("NFKC", text).strip()
    text = PROBLEM.sub("", text, count=1)
    cut = SOLUTION.search(text)
    if cut and cut.start() > 0:
        text = text[: cut.start()]
    return normalized(text.strip(" \n\t*#"))


def load_exclusions(path):
    """Accept one stem per line, or native benchmark JSONL including multiline stems."""
    result = set()
    with path.open(encoding="utf-8-sig") as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            if path.suffix.lower() == ".jsonl":
                row = json.loads(line)
                line = next(
                    (
                        row.get(k)
                        for k in ("question", "problem", "prompt", "ctx", "input", "context")
                        if row.get(k)
                    ),
                    None,
                )
                if not isinstance(line, str):
                    raise ValueError(f"Missing benchmark prompt at line {i}")
            for key in (normalized(line), problem_stem(line)):
                if key:
                    result.add(key)
    if not result:
        raise ValueError("Empty benchmark exclusions")
    return sorted(result)


class Exclusions:
    """Find normalized benchmark stems embedded in long documents in one pass."""

    def __init__(self, entries):
        self.index = ahocorasick.Automaton()
        self.short = set()
        for entry in entries:
            for key in (normalized(entry), problem_stem(entry)):
                if len(key) >= 8 or re.search(r"[\u4e00-\u9fff]", key) and len(key) >= 4:
                    self.index.add_word(key, True)
                elif key:
                    self.short.add(key)
        if self.index:
            self.index.make_automaton()

    def matches(self, text, keys):
        return any(key in self.short for key in keys) or (
            bool(self.index) and next(self.index.iter(text), None) is not None
        )
