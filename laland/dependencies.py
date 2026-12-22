"""Conservative, checkable delayed questions. Never generate replacement training answers."""

import operator
import re
from decimal import Decimal

from .benchmarks import boxed

_ASSIGNMENT = re.compile(r"(?<![A-Za-z])([a-zA-Z])\s*=\s*(-?\d{1,12})(?![\d.]\d)")
_EXPR = re.compile(
    r"(?:what is|find|calculate|evaluate|compute|求|计算)\s*(?:the value of\s+)?"
    r"([a-z])\s*([+*\-×])\s*([a-z])(?:\s*的值)?[?？.。!！]*",
    re.I,
)
_OPS = {"+": operator.add, "-": operator.sub, "*": operator.mul, "×": operator.mul}


# A worked solution can establish which premise quantities are actually needed.
# Accept exact integer operations only. Never parse or execute source code.
_EQUATION = re.compile(
    r"(?<![\d.,+*/=\-])(\d{1,12})\s*([+*/×÷\-]|\\times|\\div)\s*"
    r"(\d{1,12})\s*=\s*(\d{1,12})(?!\d|[.,]\d|\s*[+*/×÷\-]\s*\d)"
)
_QUESTION = re.compile(
    r"\b(?:how many|how much|how long|how far|what|find|calculate|determine|compute)\b"
    r"|多少|几|求|计算",
    re.I,
)


def worked_offsets(premise, query, answer, numbers, final):
    """Verify a dependency path from premise literals to the supplied answer."""
    if not _QUESTION.search(query) or not 2 <= len(numbers) <= 6:
        return []
    if re.search(r"\d[.,]\d|\d\s*[%％]|[+*/×÷=]|\d\s*-\s*\d", premise):
        return []
    if re.search(r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten)\b", query, re.I):
        return []
    values = [int(m[0]) for m in numbers]
    if min(values) <= 0 or final in values or len(set(values)) != len(values):
        return []
    deps = {v: {i} for i, v in enumerate(values)}
    for m in _EQUATION.finditer(answer):
        left, right, result = map(int, m.group(1, 3, 4))
        op = m[2].replace(r"\times", "×").replace(r"\div", "÷")
        if left not in deps or right not in deps or result in deps or result <= 0:
            continue
        if deps[left] & deps[right]:
            continue
        if re.search(r"[+*/×÷\-]\s*$", answer[max(0, m.start() - 10) : m.start()]):
            continue
        if op in ("/", "÷"):
            if left != right * result:
                continue
        elif _OPS[op](left, right) != result:
            continue
        deps[result] = deps[left] | deps[right]
        if result == final and len(deps[result]) == len(values):
            return [n.start() for n in numbers]
    return []


def dependency_offsets(premise, query, answer):
    """Return the character offsets of necessary operands, or reject the pair.

    Accept a referenced expression, two quantities with an explicit shared
    unit, or a verified arithmetic derivation. Require agreement with the
    source's final numeric answer and reject a self-contained numeric question.
    """
    query = query.strip().replace("$", "").replace(r"\times", "×")
    if re.search(r"\d", query):
        return []
    numbers = list(re.finditer(r"-?\d+", premise))
    if any(len(m[0]) > 12 for m in numbers):
        return []
    final = boxed(answer.split("####")[-1]).strip(" \t\n.$。")
    if not re.fullmatch(r"-?\d{1,25}", final):
        return []
    evidence = worked_offsets(premise, query, answer, numbers, int(final))
    if evidence:
        return evidence
    if len(numbers) != 2:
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


_ATTRIBUTE = re.compile(
    r"(?:[:：=]|\b(?:is|was)\b|为|是)[ \t]*[¥￥$]?[ \t]*(?P<value>[+-]?\d+(?:[.,]\d+)*)",
    re.I,
)


def displayed_update(tok, ids):
    """Find two numeric readings of the same explicit field in a web passage.

    Return the repeated key and second value's token positions in the original
    record. Do not manufacture a value, retokenize a target or infer chronology.
    """
    if not tok or len(ids) < 24:
        return None
    text = tok.decode(ids[1:-1])
    fields = {}
    for m in _ATTRIBUTE.finditer(text):
        prefix = text[max(0, m.start() - 64) : m.start()]
        label = re.split(r"[\n\r\t.!?;,|，。！？；：:=<>]", prefix)[-1].strip()
        if not 4 <= len(label) <= 48:
            continue
        if (
            len(re.findall(r"[A-Za-z]{2,}", label)) < 2
            and len(re.findall(r"[\u4e00-\u9fff]", label)) < 4
        ):
            continue
        start = m.start() - len(prefix) + prefix.rindex(label)
        key = text[start : m.start("value")].strip()
        fields.setdefault(key, []).append((start, m.start("value"), m.end("value"), m["value"]))
    encoding = None
    for key, occurrences in fields.items():
        if len(occurrences) != 2:
            continue
        a, b = occurrences
        if any(len(o[3]) > 24 or o[3].count(".") > 1 for o in occurrences):
            continue
        if Decimal(a[3].replace(",", "")) == Decimal(b[3].replace(",", "")):
            continue
        if encoding is None:
            encoding = tok.encode(text)
            if encoding.ids != ids[1:-1]:
                return None
        offsets = encoding.offsets
        slots = []
        for begin, number, end, value in (a, b):
            first = next((i for i, (_, stop) in enumerate(offsets) if stop > begin), None)
            last = next((i for i, (_, stop) in enumerate(offsets) if stop > number), None)
            if first is None or last is None or not 2 <= last - first <= 32:
                break
            left, right = first + 1, last + 1
            if right + 8 > len(ids) - 1 or offsets[last + 7][1] < end:
                break
            if tok.decode(ids[left:right]).strip() != key or not tok.decode(
                ids[right : right + 8]
            ).lstrip().startswith(value):
                break
            slots.append((left, right))
        if len(slots) == 2:
            (i, j), (u, v) = slots
            if j + 8 <= u and ids[i:j] == ids[u:v]:
                return u, v
    return None
