"""Preflight the exact constructed evaluation prompts without loading any checkpoint."""

import numpy as np
import sys
from pathlib import Path
from distance import prompts, CAP, HALF, PAGE, require, checksum


def check(path):
    require(
        checksum(path) == "214f5ce73b76a915f2a27026cdfb9a7b8d6ad7ffa026a03a56e34c53d0095dd2",
        "unrecognized panel",
    )
    docs = np.fromfile(path, dtype="<u4").reshape(4, 64, 16896)
    gaps = []
    for lang in (0, 1):
        for rep in (0, 1):
            plain, altered, queries, pages = prompts(docs[lang, 32 * rep : 32 * (rep + 1)])
            for query, p in zip(queries, pages, strict=True):
                require(np.array_equal(altered[p * PAGE : p * PAGE + 12], query), "evidence")
                require(
                    query[:8].tobytes() not in plain.tobytes()
                    and query[8:].tobytes() not in plain.tobytes(),
                    "removal",
                )
                gaps.append(CAP - 15 - (p * PAGE + 12))
    far = [x for x in gaps if x > HALF]
    require(len(far) == 20, "far count")
    print("verified 4 development streams, 40 paired queries, 20 far", min(far), max(far))


if __name__ == "__main__":
    check(Path(sys.argv[1]))
