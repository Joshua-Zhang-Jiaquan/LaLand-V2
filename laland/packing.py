"""Deterministic source-debt sampling. Evidence metadata stays outside the token stream."""

import re
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import dataclass, field
from heapq import heappop, heappush

from .data import MARK, MIX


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
        if end < 16 or x.count(MARK["assistant"]) != 1:
            return None
        # Retain complete premise sentences. No arbitrary split through math or a BPE character.
        user = x.index(MARK["user"]) + 1
        text = tok.decode(x[user:end])
        boundaries = list(re.finditer(r"(?:[.!?]\s+|[。！？]|\n+)", text))
        candidates = [m.end() for m in boundaries if 8 <= m.end() <= len(text) - 6]
        if not candidates:
            return None
        premise = text[: candidates[-1]]
        count = len(tok.encode(premise).ids)
        split = user + count
        if tok.decode(x[user:split]) != premise or not re.search(r"[0-9=+∑∫]", premise):
            return None
        final = tok.decode(x[x.index(MARK["answer"]) + 1 : -1]).strip()
        if final and final in text[candidates[-1] :]:
            return None
        prefix.add(doc, 0, split, True)
        tail.marker("query", doc)
        tail.add(doc, split, end, True)
        tail.add(doc, end)
        if not any(tail.mask):
            return None
        tail.answers[tail.mask.index(True)] = [user]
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
        if state:
            self.cursor.update(state["cursor"])
            self.pending.update(state["pending"])
            self.deferred.update(state["deferred"])
            for key in ("used", "labels"):
                getattr(self, key).update({k: Counter(v) for k, v in state[key].items()})
            self.linked.update(state["linked"])

    def state(self):
        return deepcopy(
            {
                key: dict(getattr(self, key))
                for key in ("cursor", "pending", "deferred", "used", "labels", "linked")
            }
        )

    def refill(self, src, n=4, limit=None):
        q = self.pending[src]
        # Keep only row numbers for oversized QA. A queue of long reasoning
        # records must not starve the early 4K windows of shorter examples.
        waiting = self.deferred[src]
        if limit is None:
            limit = self.context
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
        doc["ids"] = doc["ids"][n:]
        doc["mask"] = doc["mask"][n:]
        doc["offset"] = doc.get("offset", 0) + n
        return part

    def support(self, length):
        total = sum(self.linked.values()) + length
        kinds = sorted(TASKS, key=lambda k: self.linked[k] - total * TASKS[k])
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
                    peer = None
                    if kind == "math":
                        question = self.corpus.tok.decode(
                            doc["ids"][: doc["ids"].index(MARK["assistant"])]
                        )
                        if not re.search(r"[0-9=+∑∫]", question):
                            continue
                    if kind in ("related", "update"):
                        text = self.corpus.tok.decode(doc["ids"])
                        words = set(re.findall(r"\w{4,}|[\u4e00-\u9fff]{2,}", text.lower()))
                        peer = next(
                            (
                                p
                                for p, other in zip(pool, texts)
                                if p is not doc and any(w in other for w in words)
                            ),
                            None,
                        )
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
                    self.linked[kind] += length
                    return pair
        raise ValueError("No viable linked source within the remaining web/QA quotas")

    def window(self, length, linked):
        if linked:
            support, tail = self.support(length)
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
            if linked and ex.mask[0]:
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
