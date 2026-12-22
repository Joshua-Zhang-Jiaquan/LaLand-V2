"""Deterministic source-debt sampling. Evidence metadata stays outside the token stream."""

import re
from array import array
from collections import Counter, defaultdict
from copy import copy, deepcopy
from dataclasses import dataclass, field
from heapq import heappop, heappush

from .data import MARK, MIX
from .dependencies import dependency_offsets


@dataclass
class Example:
    ids: list = field(default_factory=list)
    mask: list = field(default_factory=list)
    provenance: list = field(default_factory=list)
    answers: dict = field(default_factory=dict)
    task: str = "plain"

    def add(self, doc, start=0, end=None, masked=False):
        ids = doc["ids"][start:end]
        self.provenance.append(
            (
                len(self.ids),
                len(ids),
                doc["src"],
                doc["ref"],
                doc["family"],
                start + doc.get("offset", 0),
            )
        )
        self.ids.extend(ids)
        self.mask.extend([False] * len(ids) if masked else doc["mask"][start:end])

    def marker(self, name, doc):
        self.add(dict(doc, ids=[MARK[name]], mask=[False], offset=-1))

    def extend(self, other):
        base = len(self.ids)
        self.ids.extend(other.ids)
        self.mask.extend(other.mask)
        self.provenance.extend((p + base, *rest) for p, *rest in other.provenance)
        # A delayed question already refers to absolute evidence positions in the prefix.
        self.answers.update({p + base: positions for p, positions in other.answers.items()})

    def portions(self):
        for start, n, src, *_ in self.provenance:
            yield src, n, sum(self.mask[max(1, start) : start + n])


TASKS = {"span": 0.4, "related": 0.25, "math": 0.20, "update": 0.15}


def anchor(doc, kind, peer=None, tok=None):
    """Return a continuous evidence prefix and a delayed question/answer suffix."""
    x = doc["ids"]
    prefix = Example(task=kind)
    tail = Example()
    if kind == "math":
        if not doc["src"].startswith("qa_") or MARK["answer"] not in x:
            return None
        end = x.index(MARK["assistant"])
        if x.count(MARK["user"]) != 1 or x.count(MARK["assistant"]) != 1:
            return None
        # Retain complete premise sentences. No arbitrary split through math or a BPE character.
        user = x.index(MARK["user"]) + 1
        text = tok.decode(x[user:end])
        boundaries = list(re.finditer(r"(?:[.!?]\s+|[。！？]|\n+)", text))
        candidates = [m.end() for m in boundaries if 8 <= m.end() <= len(text) - 6]
        if not candidates:
            return None
        premise = text[: candidates[-1]].rstrip()
        count = len(tok.encode(premise).ids)
        split = user + count
        if tok.decode(x[user:split]) != premise or not re.search(r"[0-9=+∑∫]", premise):
            return None
        final = tok.decode(x[x.index(MARK["answer"]) + 1 : -1]).strip()
        chars = dependency_offsets(premise, text[len(premise) :], final)
        if not chars:
            return None
        encoding = tok.encode(text)
        if encoding.ids != x[user:end]:
            return None
        evidence = [
            user + i
            for i, (a, b) in enumerate(encoding.offsets)
            if any(a <= pos < b for pos in chars)
        ]
        if not evidence or any(i >= split for i in evidence):
            return None
        prefix.add(doc, 0, split, True)
        tail.marker("query", doc)
        tail.add(doc, split, end, True)
        tail.add(doc, end)
        if not any(tail.mask):
            return None
        tail.answers[tail.mask.index(True)] = evidence
        return prefix, tail
    if len(x) < 24 or doc["src"] not in ("en_cc", "zh_cc"):
        return None
    # A source-specific cloze, or the continuation of a fragment from one of
    # two related passages. A repeated fragment invalidates the cloze.
    start = len(x) // 2
    stop = min(start + 8, len(x) - 1)
    if kind in ("related", "update"):
        if peer is None or peer["family"] == doc["family"]:
            return None
        prefix.marker("passage", peer)
        prefix.add(peer, masked=True)
        if kind == "update":
            # Two different continuations of an identical key.
            n = 0
            for a, b in zip(x[1:], peer["ids"][1:]):
                if a != b:
                    break
                n += 1
            if n < 4 or n + 9 >= min(len(x), len(peer["ids"])):
                return None
            start = n + 1
            stop = start + 8
            if tok is not None:
                key = tok.decode(x[max(1, start - 16) : start]).strip()
                a, b = (tok.decode(ids[start:stop]) for ids in (x, peer["ids"]))
                # Two actual values of the same stated attribute, ordered by display.
                values = [re.match(r"\s*[+\-]?\d+(?:[.,]\d+)?", value) for value in (a, b)]
                if not all(values) or values[0][0].strip() == values[1][0].strip():
                    return None
                if not re.search(r"(?:[:：=]|\bis|\bwas|为|是)$", key, re.I):
                    return None
    answer = x[start:stop]
    if sum(x[i : i + len(answer)] == answer for i in range(len(x))) != 1:
        return None
    if peer and any(peer["ids"][j : j + len(answer)] == answer for j in range(len(peer["ids"]))):
        return None
    evidence = len(prefix.ids) + 1 + start
    prefix.marker("passage", doc)
    prefix.add(doc, masked=True)
    tail.marker("latest" if kind == "update" else "query", doc)
    tail.add(doc, max(1, start - 16), start, True)
    if kind == "span":
        tail.marker("gap", doc)
        tail.add(doc, stop, min(stop + 16, len(x) - 1), True)
    tail.marker("answer", doc)
    tail.answers[len(tail.ids)] = [evidence]
    tail.add(doc, start, stop)
    return prefix, tail


def unique_evidence(ex):
    """Check eight-token exact answers across the entire finished stream, including joins."""
    data = array("H", ex.ids).tobytes()
    for pos, expected in ex.answers.items():
        needle = data[2 * pos : 2 * (pos + 8)]
        if len(needle) != 16:
            return False
        offset = 0
        matches = []
        while (found := data.find(needle, offset, 2 * pos)) != -1:
            if found % 2 == 0:
                matches.append(found // 2)
                if len(matches) > 1:
                    return False
            offset = found + 1
        if matches != expected:
            return False
    return True


class Sampler:
    def __init__(self, corpus, training, state=None):
        self.corpus = corpus
        self.stages = {s["id"]: s for s in training["schedule"]}
        self.cursor = Counter()
        self.pending = defaultdict(list)
        self.deferred = defaultdict(list)
        self.used = defaultdict(Counter)
        self.labels = defaultdict(Counter)
        self.linked = Counter()
        self.requested = Counter()
        if state:
            self.cursor.update(state["cursor"])
            self.pending.update(state["pending"])
            self.deferred.update(state["deferred"])
            for key in ("used", "labels"):
                getattr(self, key).update({k: Counter(v) for k, v in state[key].items()})
            self.linked.update(state["linked"])
            self.requested.update(state.get("requested", state["linked"]))

    def state(self):
        return deepcopy(
            {
                key: dict(getattr(self, key))
                for key in (
                    "cursor",
                    "pending",
                    "deferred",
                    "used",
                    "labels",
                    "linked",
                    "requested",
                )
            }
        )

    def refill(self, src, n=4, limit=None):
        q = self.pending[src]
        # Keep only row numbers for oversized QA. A queue of long reasoning
        # records must not starve the early 4K windows of shorter examples.
        waiting = self.deferred[src]
        if limit is None:
            limit = self.context
        if src.startswith("qa_"):
            # A 4K window may follow a 16K window. Requeue pending long answers by index.
            for j in reversed(range(len(q))):
                if len(q[j]["ids"]) > self.context:
                    doc = q.pop(j)
                    heappush(waiting, (len(doc["ids"]), doc["index"]))
        while len(q) < n:
            if waiting and waiting[0][0] <= limit:
                _, i = heappop(waiting)
                doc = self.corpus.get(src, "train", i)
            else:
                i = self.cursor[src]
                doc = self.corpus.get(src, "train", i)
                if doc is None:
                    break
                self.cursor[src] += 1
                if src.startswith("qa_") and len(doc["ids"]) > self.context:
                    heappush(waiting, (len(doc["ids"]), i))
                    continue
            if src.startswith("qa_"):
                doc = dict(doc, index=i)
            q.append(doc)
        return q

    def remaining(self, src):
        return self.quotas.get(src, 0) - self.used[self.stage][src]

    def sources(self):
        # Weighted fair queuing by fraction already consumed.
        return sorted(
            (s for s in MIX if self.remaining(s) > 0),
            key=lambda s: self.used[self.stage][s] / self.quotas[s],
        )

    def charge(self, example):
        for src, n, labels in example.portions():
            self.used[self.stage][src] += n
            self.labels[self.stage][src] += labels

    def take(self, room):
        split = None
        for src in self.sources():
            limit = min(room, self.remaining(src))
            q = self.refill(src)
            sizes = [(len(d["ids"]), i) for i, d in enumerate(q) if len(d["ids"]) <= limit]
            if sizes:
                return q.pop(max(sizes)[1])
            if q and split is None and not src.startswith("qa_"):
                split = (src, limit)
                break
        if split is None:
            # QA responses are indivisible. At a stage tail fill residual space
            # from web sources only within the runbook's 0.1% tolerance.
            for src in ("en_cc", "zh_cc"):
                allowance = self.remaining(src) + self.quotas.get(src, 0) // 1000
                if allowance > 0 and self.refill(src):
                    split = (src, min(allowance, room, len(self.pending[src][0]["ids"])))
                    break
        if split is None:
            raise ValueError(
                f"No valid record fits {room} positions. Check inventory and QA length distribution."
            )
        src, n = split
        doc = self.pending[src][0]
        part = dict(doc, ids=doc["ids"][:n], mask=doc["mask"][:n])
        if n == len(doc["ids"]):
            return self.pending[src].pop(0)
        self.pending[src][0] = dict(
            doc, ids=doc["ids"][n:], mask=doc["mask"][n:], offset=doc.get("offset", 0) + n
        )
        return part

    def support(self, length, excluded):
        total = sum(self.linked.values()) + length
        # Service each task's target share even when one task repeatedly falls back.
        # Otherwise unavailable updates can starve eligible math and related pairs.
        kinds = sorted(TASKS, key=lambda k: self.requested[k] - total * TASKS[k])
        for kind in dict.fromkeys((kinds[0], "span")):
            for src in self.sources():
                if kind == "math" and not src.startswith("qa_"):
                    continue
                if kind != "math" and src not in ("en_cc", "zh_cc"):
                    continue
                pool = self.refill(src, 12)
                texts = (
                    [self.corpus.tok.decode(p["ids"]).lower() for p in pool]
                    if kind in ("related", "update")
                    else []
                )
                for i, doc in enumerate(pool):
                    if doc["ref"] in excluded:
                        continue
                    peer = None
                    if kind == "math":
                        question = self.corpus.tok.decode(
                            doc["ids"][: doc["ids"].index(MARK["assistant"])]
                        )
                        if not re.search(r"[0-9=+∑∫]", question):
                            continue
                    if kind in ("related", "update"):
                        words = set(re.findall(r"[a-z]{5,}|[\u4e00-\u9fff]{2,4}", texts[i]))
                        words -= {
                            "there",
                            "their",
                            "which",
                            "would",
                            "about",
                            "these",
                            "other",
                            "where",
                            "those",
                            "after",
                            "could",
                        }
                        matches = []
                        for p, other in zip(pool, texts):
                            if p is doc or p["family"] == doc["family"]:
                                continue
                            if kind == "update" and doc["ids"][1:5] != p["ids"][1:5]:
                                continue
                            score = sum(w in other for w in words)
                            if score:
                                matches.append((score, p))
                        pair = None
                        for _, peer in sorted(matches, key=lambda m: -m[0]):
                            pair = anchor(doc, kind, peer, self.corpus.tok)
                            if pair and sum(len(e.ids) for e in pair) <= min(
                                self.remaining(src), length // 2
                            ):
                                break
                    else:
                        pair = anchor(doc, kind, peer, self.corpus.tok)
                    if not pair:
                        continue
                    n = sum(len(e.ids) for e in pair)
                    if n > min(self.remaining(src), length // 2):
                        continue
                    pool.pop(i)
                    if peer:
                        pool.remove(peer)
                    for e in pair:
                        self.charge(e)
                    self.requested[kinds[0]] += length
                    self.linked[kind] += length
                    return pair
        raise ValueError("No viable linked source within the remaining web/QA quotas")

    def shortfalls(self):
        return dict(self.requested - self.linked)

    def window(self, length, linked):
        if not linked:
            return self._pack(length, False, None)
        # Commit a linked stream only once the completed prefix passes the copy check.
        # Record token lists are immutable. Copy the queues, not their payloads.
        excluded = set()
        for _ in range(12):
            trial = copy(self)
            trial.pending = defaultdict(list, {s: q.copy() for s, q in self.pending.items()})
            trial.deferred = defaultdict(list, {s: q.copy() for s, q in self.deferred.items()})
            trial.cursor = self.cursor.copy()
            trial.linked = self.linked.copy()
            trial.requested = self.requested.copy()
            trial.used = deepcopy(self.used)
            trial.labels = deepcopy(self.labels)
            (ex,) = trial._pack(length, True, excluded)
            distinct = {ref for _, _, _, ref, _, _ in ex.provenance}
            if ex.task == "math" or (
                unique_evidence(ex) and (ex.task != "update" or len(distinct) >= 3)
            ):
                self.__dict__.update(vars(trial))
                return [ex]
            excluded.add(ex.provenance[-1][3])
        raise ValueError("Repeated answer in linked context after 12 candidate anchors")

    def _pack(self, length, linked, excluded):
        if linked:
            support, tail = self.support(length, excluded)
            length -= len(support.ids) + len(tail.ids)
            prefix = Example(task=support.task)
            # Vary evidence depth while leaving space to archive it.
            before = int(support.provenance[0][4][:8], 16) % max(1, length * 3 // 4)
            before = min(before, max(0, length - 640))
            if before:
                for positions in tail.answers.values():
                    for i in range(len(positions)):
                        positions[i] += before
        examples = []
        while length:
            if linked and len(prefix.ids) == before:
                prefix.extend(support)
            room = (
                min(length, before - len(prefix.ids))
                if linked and len(prefix.ids) < before
                else length
            )
            doc = self.take(room)
            ex = Example()
            ex.add(doc)
            if linked and prefix.ids and ex.mask[0]:
                # Fragments continue inside one linked example.
                self.labels[self.stage][doc["src"]] += 1
            self.charge(ex)
            if linked:
                prefix.extend(ex)
            else:
                # A packed document's first input is never predicted from its predecessor.
                ex.mask[0] = False
                examples.append(ex)
            length -= len(ex.ids)
        if linked:
            prefix.extend(tail)
            return [prefix]
        return examples

    def batch(self, row):
        self.stage = row["stage"]
        self.context = row["context"]
        self.quotas = self.stages[self.stage]["quota_tokens"]
        batch = []
        for i in range(row["streams"]):
            batch.extend(self.window(row["context"], i < row["linked_streams"]))
        if row["local_step"] == self.stages[self.stage]["updates"]:
            deficits = {
                src: self.remaining(src)
                for src, target in self.quotas.items()
                if abs(self.remaining(src)) > target // 1000
            }
            if deficits:
                raise ValueError(f"Stage {self.stage} quota tolerance exceeded: {deficits}")
        return batch
