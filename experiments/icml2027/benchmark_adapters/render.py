"""Pure prompt renderers for the internal zero-shot comparison.

Input rows are normalized by an independent custodian. Expose display text only.
No grader, reference answer, scorer source or dataset access belongs here.
"""

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import re
import string

from benchmarks.verify import REGISTRY, audit, check


SOURCE_SHA256 = "b367364291395ddc5d899b7e252359f82a6cd4233cb2cf69ada90e29f233fef6"
LONG = ("ruler", "longbench", "longbench_v2", "babilong", "nolima")
MATH = ("gsm8k", "math_500", "cmath")
# Inclusive bounds refer to visible alternatives, not labels known to be correct.
CHOICE = {
    "hellaswag": (4, 4),
    "arc_easy": (2, 26),
    "arc_challenge": (2, 26),
    "piqa": (2, 2),
    "winogrande": (2, 2),
    "mmlu": (4, 4),
    "mmlu_pro": (2, 10),
    "ceval": (4, 4),
    "cmmlu": (4, 4),
    "boolq": (2, 2),
    "openbookqa": (4, 4),
}
CODE = "humaneval_plus"
# RULER supplies a pre-rendered generator prompt. LongBench supplies task-specific
# templates. Preserve those texts, committing the upstream recipe independently.
VERBATIM = ("ruler", "longbench", CODE)
TEXT = {
    "longbench_v2": "{context}\n\n{question}\n{menu}\nReply with the letter of the answer.",
    "babilong": "{context}\n\n{question}\nGive only the answer.",
    "nolima": "{context}\n\n{question}\nAnswer briefly.",
    "hellaswag": "{context}\nChoose the most plausible continuation.\n{menu}\nAnswer:",
    "arc_easy": "{question}\n{menu}\nAnswer:",
    "arc_challenge": "{question}\n{menu}\nAnswer:",
    "piqa": "{goal}\nChoose the better solution.\n{menu}\nAnswer:",
    "winogrande": "Fill the blank in the sentence.\n{sentence}\n{menu}\nAnswer:",
    "mmlu": "{question}\n{menu}\nAnswer:",
    "mmlu_pro": "{question}\n{menu}\nAnswer:",
    "ceval": "{question}\n{menu}\n答案：",
    "cmmlu": "{question}\n{menu}\n答案：",
    "boolq": "{passage}\n{question}\n{menu}\nAnswer:",
    "openbookqa": "{question}\n{menu}\nAnswer:",
    "gsm8k": "{problem}\nGive the final numerical answer.",
    "math_500": "{problem}\nGive the final answer.",
    "cmath": "{problem}\n请给出最终答案。",
}
# Editorial prompts are internal. These are never passed off as official templates.
TEXT.update({name: "{prompt}" for name in VERBATIM})


def canonical(obj):
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def fingerprint(value):
    return isinstance(value, str) and bool(re.fullmatch("[a-f0-9]{64}", value))


def text(value):
    return type(value) is str and bool(value.strip()) and "\x00" not in value


@lru_cache(maxsize=1)
def _ledger():
    raw = REGISTRY.read_bytes()
    check(digest(raw) == SOURCE_SHA256, "source ledger revision changed")
    reg = json.loads(raw)
    audit(reg)
    keys = set(CHOICE) | set(LONG) | set(MATH) | {CODE}
    check(set(TEXT) == keys == {x["id"] for x in reg["suites"]}, "adapter coverage")
    for spec in reg["suites"]:
        k = spec["id"]
        mode = "choice" if k in CHOICE else "isolated_code" if k == CODE else "generate"
        check(spec["mode"] == mode, "pinned mode")
        if mode == "choice":
            check(spec["normalization"] == "sum", "literal candidate protocol")
    return {x["id"]: canonical(x) for x in reg["suites"]}


def source(name):
    check(type(name) is str and name in _ledger(), "unregistered suite")
    return json.loads(_ledger()[name])


@dataclass(frozen=True)
class Variant:
    """One language/task and optionally one native long-context budget."""

    suite: str
    task: str
    language: str
    upstream_template_sha256: str
    native_prompt_cap: int | None = None

    def __post_init__(self):
        source(self.suite)
        check(
            isinstance(self.task, str)
            and re.fullmatch("[a-z0-9][a-z0-9_.+-]{0,79}", self.task)
            and self.language in ("en", "zh", "mixed", "code")
            and fingerprint(self.upstream_template_sha256),
            "missing task, language or upstream template pin",
        )
        if self.suite in LONG:
            check(
                type(self.native_prompt_cap) is int and self.native_prompt_cap > 0,
                "long suite requires its native prompt cap",
            )
        else:
            check(self.native_prompt_cap is None, "native prompt cap only applies to long tasks")
        if self.suite in ("ceval", "cmmlu", "cmath"):
            check(self.language == "zh", "Chinese task")
        check((self.suite == CODE) == (self.language == "code"), "code language")

    @property
    def template(self):
        """Byte commitment for the complete internal rendering convention."""
        label = self.suite in CHOICE
        return canonical(
            {
                "protocol": "internal-zero-shot-v1",
                "source": SOURCE_SHA256,
                "suite": self.suite,
                "task": self.task,
                "language": self.language,
                "upstream_template_sha256": self.upstream_template_sha256,
                "native_prompt_cap": self.native_prompt_cap,
                "instruction": TEXT[self.suite],
                "menu_format": (
                    "{letter}. {option}" if label or self.suite == "longbench_v2" else None
                ),
                "menu_separator": "\n",
                "fixed_options": ["no", "yes"] if self.suite == "boolq" else None,
                "labels": "space + uppercase ASCII letter" if label else None,
                "mode": source(self.suite)["mode"],
                "normalization": source(self.suite)["normalization"],
                "output_limit": source(self.suite)["limit"],
                "decoding": "minimum summed NLL" if label else "greedy to EOS or limit",
                "truncate": False,
            }
        )


def render(variant, ordinal, fields):
    """Render from allowlisted display fields, preserving spaces and source order."""
    check(type(ordinal) is int and ordinal >= 0, "invalid row ordinal")
    check(type(fields) is dict, "display fields")
    name = variant.suite
    pattern = TEXT[name]
    keys = {k for _, k, _, _ in string.Formatter().parse(pattern) if k}
    has_menu = "menu" in keys
    keys.discard("menu")
    displayed = keys | ({"options"} if has_menu and name != "boolq" else set())
    check(fields.keys() == displayed, "unapproved display fields")
    check(all(text(fields[k]) for k in keys), "missing display text")
    values = {k: fields[k] for k in keys}
    if name == "winogrande":
        check(values["sentence"].count("_") == 1, "single unresolved blank required")
    if has_menu:
        options = ["no", "yes"] if name == "boolq" else fields["options"]
        lo, hi = CHOICE.get(name, (4, 4))
        check(
            type(options) is list and lo <= len(options) <= hi and all(map(text, options)),
            "invalid alternatives",
        )
        letters = tuple(string.ascii_uppercase[: len(options)])
        values["menu"] = "\n".join(f"{k}. {v}" for k, v in zip(letters, options, strict=True))
    # Do not seed model requests with source IDs, grading metadata or reference fields.
    key = digest(canonical([digest(variant.template), ordinal]))
    request = {"id": key, "suite": name, "prompt": pattern.format(**values)}
    if name in CHOICE:
        request["choices"] = [" " + k for k in letters]
    return request
