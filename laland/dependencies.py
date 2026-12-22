"""Conservative, checkable delayed questions. Never generate replacement training answers."""

import operator
import re

from .benchmarks import boxed

_ASSIGNMENT = re.compile(r"(?<![A-Za-z])([a-zA-Z])\s*=\s*(-?\d{1,12})(?![\d.]\d)")
_EXPR = re.compile(
    r"(?:what is|find|calculate|evaluate|compute|求|计算)\s*(?:the value of\s+)?"
    r"([a-z])\s*([+*\-×])\s*([a-z])(?:\s*的值)?[?？.。!！]*",
    re.I,
)
_OPS = {"+": operator.add, "-": operator.sub, "*": operator.mul, "×": operator.mul}


def dependency_offsets(premise, query, answer):
    """Return the character offsets of necessary operands, or reject the pair.

    Accept a referenced expression with unique bindings or a two-quantity
    total with an explicit shared unit. Require agreement with the source's
    final numeric answer and reject a self-contained numeric question.
    """
    query = query.strip().replace("$", "").replace(r"\times", "×")
    if re.search(r"\d", query):
        return []
    numbers = list(re.finditer(r"-?\d+", premise))
    if len(numbers) != 2 or any(len(m[0]) > 12 for m in numbers):
        return []
    final = boxed(answer.split("####")[-1]).strip(" \t\n.$。")
    if not re.fullmatch(r"-?\d{1,25}", final):
        return []
    expr = _EXPR.fullmatch(query)
    if expr:
        left, op, right = expr.groups()
        env = {m[1]: int(m[2]) for m in _ASSIGNMENT.finditer(premise)}
        if len(env) != 2 or {left, right} != set(env):
            return []
        a, b = env[left], env[right]
        expected = _OPS[op](a, b)
        # Both operands must matter under a one-unit change.
        if _OPS[op](a + 1, b) == expected or _OPS[op](a, b + 1) == expected:
            return []
    else:
        if not re.search(r"\b(?:in total|altogether|in all)\b|一共|总共|合计", query, re.I):
            return []
        if re.search(r"[-+*/=×]|\d[.,]\d", premise + query):
            return []
        # A count question must reference the same unit after both quantities.
        units = set(re.findall(r"[a-zA-Z]{3,}|[\u4e00-\u9fff]{1,2}", query.lower()))
        units -= set("how many the are all total there altogether".split())
        first = premise[numbers[0].end() : numbers[1].start()].lower()
        second = premise[numbers[1].end() :].lower()
        if not any(w in first and w in second for w in units):
            return []
        expected = sum(int(m[0]) for m in numbers)
    if expected != int(final):
        return []
    return [m.start() for m in numbers]
