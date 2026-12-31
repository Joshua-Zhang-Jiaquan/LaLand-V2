"""Aggregate same-member history on the cycle-four training schedule only."""

import ast
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
THRESHOLDS = (4096, 16384, 65536, 131072, 262144)
TAIL = 256
STAGES = ((65536, 8835, 10882), (131072, 10883, 11394), (262144, 11395, 11650),
          (524288, 11651, 11778))
FIRST, LAST = 8835, 8954
BATCH = 16
TASKS = ("span",) * 8 + ("related",) * 5 + ("math",) * 4 + ("update",) * 3


def require(value, message):
    if not value:
        raise ValueError(message)


def constant(file, name):
    """Read a single literal without executing the training or evaluation code."""
    tree = ast.parse((HERE / file).read_bytes())
    (node,) = [
        n for n in tree.body if isinstance(n, ast.Assign)
        and any(isinstance(v, ast.Name) and v.id == name for v in n.targets)
    ]
    return ast.literal_eval(node.value)


def packets():
    """Mirror data.bundles, excluding the screen. Keep the 15,936 adjustment."""
    start = 129
    for width, steps, batch in constant("../hl-block200/data.py", "STAGES"):
        if width == 16384:
            steps -= 128
        while steps:
            count = min(128, steps, 2**27 // (width * batch))
            yield start, width, batch, count
            steps -= count
            start += count
        if width == 16384:
            yield start, 15936, 16, 1
            start += 1
    require(start == 11779, "changed schedule")


def metadata(path, limit):
    require(not path.is_symlink() and path.is_file() and path.stat().st_size <= limit,
            "invalid packet metadata")
    return path.read_bytes()


def releases(root):
    # The trainer hashes the concatenation of per-release hex digests. Its
    # initial 128-step screen already has a public digest, so never open it.
    digests = [constant("evaluation/diagnose.py", "SCREEN")]
    tokenizer = constant("../hl-block200/data.py", "TOKENIZER")
    result = []
    for start, width, batch, count in packets():
        path = root / f"part-{start:05d}"
        require(not path.is_symlink(), "unexpected packet link")
        raw = metadata(path / "release.json", 65536)
        digests.append(hashlib.sha256(raw).hexdigest())
        info = json.loads(raw)
        require(
            info["dev"] is None and info["tokenizer"] == tokenizer
            and info["width"] == width and info["count"] == batch * count
            and info["positions"] == batch * count * width, "wrong training release",
        )
        result.append((start, count, path, info))
    inventory = hashlib.sha256("".join(digests).encode()).hexdigest()
    require(len(result) == 110 and inventory == constant("training/config.py", "INVENTORY"),
            "wrong training inventory")
    return result


def rows(path, info):
    """Authenticate before decoding. Retain one row at a time after the hash check."""
    raw = metadata(path / "rows.json", 20 << 20)
    require(hashlib.sha256(raw).hexdigest() == info["rows"], "row digest mismatch")
    if info["width"] < 65536:
        return
    text = raw.decode("ascii")
    del raw
    decoder = json.JSONDecoder()
    spaces = re.compile(r"[ \n\r\t]*")
    i = spaces.match(text).end()
    for j in range(info["count"]):
        require(text[i:i+1] == ("[" if j == 0 else ","), "row delimiter")
        row, i = decoder.raw_decode(text, spaces.match(text, i + 1).end())
        yield row
        i = spaces.match(text, i).end()
    require(text[i:].strip() == "]", "row count mismatch")


def spans(row, width):
    require(row["domain"] in ("en", "zh", "math", "qa"), "unrecognized domain")
    members = row["members"]
    lengths = [item["take"] for item in members]
    require(
        lengths and all(type(n) is int and n > 0 for n in lengths)
        and sum(lengths) == width and all(n >= 1024 for n in lengths[:-1])
        and all(item["source"].startswith(row["domain"] + "_") for item in members),
        "invalid member partition",
    )
    return lengths


def linked_labels(row, width):
    """These are injected answer positions, separate from ordinary causal targets."""
    task = row["task"]
    require(task in TASKS and len(row["answers"]) == len(row["annotations"]) == 16,
            "invalid linked annotations")
    tokens = 0
    for i, ((a, b), link) in enumerate(zip(row["answers"], row["annotations"], strict=True)):
        require(
            link["answer"] == [a, b] and type(a) is int and type(b) is int
            and a == width - 2048 + i * 128 + 96
            and 0 < b - a < 23 and (task == "math" or b - a == 4),
            "changed linked target layout",
        )
        tokens += b - a
    return tokens


def exposure(lengths, width, prior):
    """Count target tokens and 256-token continuation opportunities in one plain row."""
    end = tokens = tail = members = windows = 0
    for length in lengths:
        end += length
        eligible = max(0, length - prior)
        tokens += eligible
        tail += min(eligible, max(0, end - (width - TAIL)))
        members += eligible >= TAIL
        windows += eligible // TAIL
    return dict(
        plain_ce_tokens=tokens, final_256_ce_tokens=tail,
        rows_ending_with_continuation=int(lengths[-1] >= prior + TAIL),
        members_with_continuation=members, rows_with_continuation=int(members > 0),
        disjoint_continuations=windows,
    )


class Stage:
    def __init__(self, width, first, last):
        self.width, self.first, self.last = width, first, last
        self.step = first
        self.tasks = Counter()
        self.answers = self.continuous = self.full_tail = 0
        self.counts = {d: Counter() for d in THRESHOLDS}

    def add(self, step, batch):
        require(step == self.step <= self.last, "unexpected step")
        tasks = Counter(row["task"] for row in batch)
        expected = Counter(TASKS[((step - 1) * 4 + i) % 20] for i in range(4))
        expected["plain"] = 12
        require(tasks == expected, "wrong update composition")
        self.tasks.update(tasks)
        for row in batch:
            lengths = spans(row, self.width)
            if row["task"] != "plain":
                self.answers += linked_labels(row, self.width)
                continue
            require(row["answers"] == row["annotations"] == [], "annotated plain example")
            self.continuous += len(lengths) == 1
            self.full_tail += lengths[-1] >= TAIL
            for d in THRESHOLDS:
                self.counts[d].update(exposure(lengths, self.width, d))
        self.step += 1

    def summary(self, offset):
        require(self.step == self.last + 1, "incomplete exposure window")
        plain, linked = self.tasks["plain"], self.tasks.total() - self.tasks["plain"]
        require(plain == 3 * linked and plain + linked == (self.step - self.first) * BATCH,
                "wrong training denominators")
        by_prior = {}
        for d, c in self.counts.items():
            by_prior[str(d)] = dict(
                c, fraction_plain_ce=c["plain_ce_tokens"] / (plain * self.width),
                fraction_final_256_ce=c["final_256_ce_tokens"] / (plain * TAIL),
            )
        return dict(
            first_step=self.first, last_step=self.last, width=self.width,
            end_cursor=offset + (plain + linked) * self.width,
            physical_positions=(plain + linked) * self.width, plain_rows=plain,
            plain_ce_tokens=plain * self.width, single_member_plain_rows=self.continuous,
            single_member_final_256_rows=self.full_tail, synthetic_rows=linked,
            synthetic_rows_by_task={k: v for k, v in self.tasks.items() if k != "plain"},
            synthetic_answer_ce_tokens=self.answers, total_ce_tokens=plain * self.width + self.answers,
            by_minimum_prior_tokens=by_prior,
        )


def report(root):
    prefix = Stage(65536, FIRST, LAST)
    planned = {width: Stage(width, first, last) for width, first, last in STAGES}
    initial = 128 * 32 * 16384
    for start, count, path, info in releases(root):
        it = rows(path, info)
        if info["width"] < 65536:
            require(next(it, None) is None, "unexpected short packet")
            initial += info["positions"]
            continue
        require(info["count"] == BATCH * count, "wrong long packet size")
        stage = planned[info["width"]]
        tasks = Counter()
        for step in range(start, start + count):
            batch = [next(it) for _ in range(BATCH)]
            tasks.update(row["task"] for row in batch)
            stage.add(step, batch)
            if FIRST <= step <= LAST:
                prefix.add(step, batch)
        require(next(it, None) is None and tasks == info["tasks"], "packet totals changed")
    require(initial == 4_631_290_880, "wrong 16K boundary")
    scheduled = {}
    offset = initial
    for width, stage in planned.items():
        scheduled[str(width)] = stage.summary(offset)
        offset = scheduled[str(width)]["end_cursor"]
    require(offset == 10**10, "wrong final cursor")
    return dict(
        version=1, scope="cycle four, per reader, training metadata only",
        prefix_basis="Supplied completed step range. No execution logs checked.",
        realized_prefix=prefix.summary(initial),
        scheduled_including_prefix=scheduled,
    )
