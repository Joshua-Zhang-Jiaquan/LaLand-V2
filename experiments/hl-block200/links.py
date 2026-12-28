"""Block-aligned V2 linked supervision."""

import numpy as np, random
from data import check as require

COUNT = 16


def link(ids, task, meta, tok):
    """Add controlled key recall, two-hop lookup, two-term sums or overwritten bindings."""
    N = len(ids)
    rng = random.Random(meta["doc"])
    out = ids.copy()
    zh = meta["source"] == "zh_cc"

    def enc(text):
        return tok.encode(text, add_special_tokens=False).ids

    def put(pos, values):
        require(0 <= pos and pos + len(values) <= N, "index")
        out[pos : pos + len(values)] = values

    def unique(width):
        # Use the withheld tail for natural fragments. Avoid putting a duplicate elsewhere.
        while starts:
            start = starts.pop()
            val = ids[start : start + width].tolist()
            buf = np.asarray(val, dtype="<u4").tobytes()
            if (
                len(set(val)) >= min(3, width)
                and buf not in out[: (N - 2048)].tobytes()
                and buf not in used
            ):
                used.add(buf)
                return val
        for _ in range(100):
            val = [rng.choice(pool) for _ in range(width)]
            buf = np.asarray(val, dtype="<u4").tobytes()
            if (
                len(set(val)) >= min(3, width)
                and buf not in out[: (N - 2048)].tobytes()
                and buf not in used
            ):
                used.add(buf)
                return val
        raise ValueError("no fresh span")

    used = set()
    # The original tail is a source of disjoint fragments only. No unmodified
    # tail survives in the prompt, so repeated answers cannot be read locally.
    out[N - 2048 :] = ids[N - 6144 : N - 4096]
    starts = list(range((N - 2048), N - 8, 8))
    rng.shuffle(starts)
    pool = sorted(set(ids.tolist()) | set(enc("abcdefghijklmnopqrstuvwxyz 0123456789")))
    first = rng.sample(range(2, min((N - 6400) // 256, (N // 2 - 4096) // 128)), COUNT)
    second = rng.sample(range((N - 6400) // 256 + 1, (N - 6400) // 128), COUNT)
    active = []
    annotations = []
    # 16 query slots in the final 2K. The immediately preceding anchor consumes the full key.
    for j in range(COUNT):
        pos = first[j] * 128
        other = second[j] * 128
        ans_pos = (N - 2048) + j * 128 + 96
        key = unique(8)
        if task == "span":
            answer = unique(4)
            one = key + answer
            prompt = key
            evidence = [pos]
        elif task == "related":
            alias = unique(8)
            answer = unique(4)
            one = key + alias
            two = alias + answer
            prompt = enc("\n关联查询：" if zh else "\nFollow both entries: ") + key
            evidence = [pos, other]
        elif task == "update":
            old = unique(4)
            answer = unique(4)
            one = key + old
            two = key + answer
            prompt = enc("\n最新记录：" if zh else "\nLatest entry: ") + key
            evidence = [pos, other]
        elif task == "math":
            a, b = rng.sample(range(100, 1000), 2)
            one = key + enc(f" x={a}\n")
            two = key + enc(f" y={b}\n")
            prompt = enc("\n计算 x+y：" if zh else "\nCompute x+y for ") + key + enc(" =")
            answer = enc(str(a + b))
            require(int(tok.decode(answer)) == a + b, "sum")
            evidence = [pos, other]
        else:
            raise ValueError(task)
        require(len(one) < 128 and len(prompt) < 104 and len(answer) < 23, "slot size")
        put(pos, one)
        if len(evidence) > 1:
            require(len(two) < 128, "evidence size")
            put(other, two)
        put(ans_pos - len(prompt), prompt)
        put(ans_pos, answer)
        active.append((ans_pos, ans_pos + len(answer)))
        annotations.append(
            dict(evidence=evidence, query_start=ans_pos - len(prompt), answer=active[-1])
        )
    for ann in annotations:
        a, b = ann["answer"]
        q = ann["query_start"]
        pos = ann["evidence"][0]
        right = out[a:b]
        if task == "span":
            require(
                np.array_equal(out[a - 8 : a], out[pos : pos + 8])
                and np.array_equal(right, out[pos + 8 : pos + 12]),
                "span mismatch",
            )
        if task in ("related", "update"):
            other = ann["evidence"][1]
            require(np.array_equal(out[a - 8 : a], out[pos : pos + 8]), "key mismatch")
            shift = 8 if task == "related" else 0
            require(
                np.array_equal(out[pos + shift : pos + shift + 8], out[other : other + 8]),
                "link mismatch",
            )
            require(np.array_equal(right, out[other + 8 : other + 12]), "answer mismatch")
            if task == "update":
                require(not np.array_equal(right, out[pos + 8 : pos + 12]), "stale answer")
        if task == "math":
            import re

            other = ann["evidence"][1]
            left = tok.decode(out[pos + 8 : pos + 28].tolist())
            right_text = tok.decode(out[other + 8 : other + 28].tolist())
            x = int(re.match(r" x=(\d+)\n", left)[1])
            y = int(re.match(r" y=(\d+)\n", right_text)[1])
            require(np.array_equal(out[pos : pos + 8], out[other : other + 8]), "operand key")
            end = a - len(enc(" ="))
            require(np.array_equal(out[end - 8 : end], out[pos : pos + 8]), "query key")
            require(int(tok.decode(right.tolist())) == x + y, "encoded sum")
        require(ann["query_start"] - max(ann["evidence"]) > 4096, "insufficient separation")
    return out, active, annotations
