"""Synthetic token processes. Only the Pair field is observable at decision time."""

from typing import NamedTuple
import numpy as np
import torch
from chain_pointer.reader import Pair, N
from chain_pointer.fixtures import batch as chain
from pair_pointer.fixtures import make


class Examples(NamedTuple):
    pair: Pair
    answer: torch.Tensor


def recode(a, seed):
    # Draw a fresh global relabeling. Actual values have no lexical significance.
    rng = np.random.default_rng(seed)
    code = rng.choice(240000, size=16384, replace=False)
    return tuple(torch.from_numpy(code[x]) for x in a)


def prose(seed, rows, mode):
    """A Zipf process with optional repeated successors and recurring phrases.

    Select two plausible history pages from clean history before revealing
    any continuation. There is no language corpus or natural-text example.
    """
    rng = np.random.default_rng(seed)
    size = 512 if mode != "dense_prose" else 32
    p = np.arange(1, size + 1, dtype=np.float64) ** (-1.1)
    p /= p.sum()
    length = 25 * N + 4
    stream = rng.choice(size, size=(rows, length), p=p)
    if mode != "zipf":
        # A local symbolic transition graph emulates repeated collocations.
        graph = rng.choice(size, size=(rows, size), p=p)
        draws = rng.random((rows, length))
        row = np.arange(rows)
        for j in range(1, length):
            stream[:, j] = np.where(draws[:, j] < 0.38, graph[row, stream[:, j - 1]], stream[:, j])
    pages = stream[:, :-4].reshape(rows, 25, N)
    if mode in ("recurring", "divergent"):
        for i in range(rows):
            span = int(rng.integers(5, 10))
            phrase = rng.choice(size, size=span, p=p)
            for page in [*rng.choice(24, size=2, replace=False), 24]:
                j = int(rng.integers(N - span + 1))
                pages[i, page, j : j + span] = phrase
    history = pages[:, :-1]
    visible = pages[:, -1]
    matches = history[..., None] == visible[:, None, None, :]
    # Candidate generation uses only the prefix. Fixed overlap ranking
    # favors bigrams. Ties prefer the later record.
    score = matches.any(-2).sum(-1)
    score += 2 * (matches[..., :-1, :-1] & matches[..., 1:, 1:]).any(-2).sum(-1)
    choice = np.argsort(score * 24 + np.arange(24), axis=-1)[:, -2:][:, ::-1].copy()
    selected = history[np.arange(rows)[:, None], choice]
    answer = stream[:, -4:].copy()
    if mode == "divergent":
        # Force a previously absent continuation symbol.
        answer[:, 0] = rng.integers(700, 1200, size=rows)
    q, x, y = recode((visible, selected, answer), seed + 970001)
    return Examples(Pair(q, x, torch.from_numpy(choice)), y)


def arithmetic(seed, rows, product=False):
    """Symbolic operands, unseen per-row digit codes and a noncopyable result."""
    rng = np.random.default_rng(seed)
    q = rng.integers(64, 8000, size=(rows, N))
    x = rng.integers(64, 8000, size=(rows, 2, N))
    pos = np.stack([rng.choice(2048, size=2, replace=False) for _ in range(rows)])
    y = np.empty((rows, 4), dtype=np.int64)
    operand = y.copy()

    def place(page, record):
        i = int(rng.integers(N - len(record) + 1))
        page[i : i + len(record)] = record

    def digits(n):
        return n // np.array([1000, 100, 10, 1]) % 10

    for i in range(rows):
        for _ in range(1000):
            a, b = rng.integers(1000, 5000, size=2)
            value = (a * b) % 10000 if product else a + b
            if set(digits(value)) - (set(digits(a)) | set(digits(b))):
                break
        else:
            raise RuntimeError("could not sample an unreachable output")
        alphabet = rng.permutation(10)
        symbols = rng.choice(np.arange(9000, 10000), size=15, replace=False)
        left = symbols[: int(rng.integers(4, 8))]
        right = symbols[7 : 7 + int(rng.integers(4, 8))]
        place(q[i], np.concatenate((left, symbols[-1:], right)))
        place(x[i, 0], np.concatenate((left, alphabet[digits(a)])))
        place(x[i, 1], np.concatenate((right, alphabet[digits(b)])))
        y[i] = alphabet[digits(value)]
        operand[i] = alphabet[digits(a)]
        if rng.integers(2):
            x[i] = x[i, ::-1].copy()
            pos[i] = pos[i, ::-1].copy()
    visible, tokens, target, alternative = recode((q, x, y, operand), seed + 970001)
    pair = Pair(visible, tokens, torch.from_numpy(pos))
    unreachable = (target[..., None] == tokens.flatten(1)[:, None]).any(-1).all(-1)
    assert not unreachable.any()
    return Examples(pair, target), Examples(pair, alternative)


def ordinary(seed, key, rows, test):
    if key in ("zipf", "markov", "recurring", "dense_prose", "divergent"):
        return prose(seed, rows, key)
    if key in ("sum", "product"):
        return arithmetic(seed, rows, key == "product")[0]
    if key in ("missing_near", "dual_near", "chain_decoy", "small_alphabet"):
        name = "chain" if key == "small_alphabet" else key
        a = chain(
            seed,
            name,
            rows=rows,
            layout="unseen" if test else "train",
            high=test,
            vocabulary=32 if key == "small_alphabet" else 8192,
        )
    else:
        a = make(seed, key, rows=rows, test=test)
    y = a.gold
    if (y < 0).any():
        # Hidden answer symbols absent from every candidate. They are used
        # exclusively for verifying inability to copy after scoring.
        y = torch.arange(4).expand(rows, -1) + 210000
        assert not (a.pair.tokens[..., None] == y[:, None, None]).any()
    return Examples(a.pair, y)


CORE = (
    "direct",
    "near",
    "tail",
    "update",
    "chain",
    "chain_tail",
    "missing",
    "missing_near",
    "zipf",
    "markov",
    "recurring",
    "sum",
)
SHIFT = (
    "separator",
    "neighbor",
    "dual_near",
    "chain_decoy",
    "small_alphabet",
    "competing",
    "nested",
    "missing_link",
    "dense_prose",
    "divergent",
    "product",
)


def split(seed, rows, groups=CORE, test=True):
    return {name: ordinary(seed + i, name, rows, test) for i, name in enumerate(groups)}


def twins(seed, rows):
    a = ordinary(seed, "direct", rows, True)
    override = Examples(a.pair, torch.arange(4).expand(rows, -1) + 220000)
    total, operand = arithmetic(seed + 1, rows)
    return {"hidden_override": (a, override), "operand_or_sum": (operand, total)}
