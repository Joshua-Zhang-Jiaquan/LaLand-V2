"""Independent direct indexing of authenticated, private AR development sums."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from loop_effect import reproduce as r


LABELS = ("4096", "16384", "base4096", "base16384")
DOMAINS = ("english", "chinese", "math", "qa")


def generation(rows, result):
    linked = [z["result"] for z in rows[:32]]
    single = [z["result"] for z in rows[32:]]
    n = r.generation(linked, single, result)
    expected = {}
    for group in ("linked", "intact", "removed"):
        data = (
            [q for z in linked for q in z["answers"]]
            if group == "linked"
            else [z[group] for z in single]
        )
        flags = {}
        for metric in ("exact", "first"):
            values = np.array(
                [[q["scores"][a][metric] for a in r.ARMS] for q in data], dtype=np.int16
            )
            r.require(np.isin(values, (0, 1)).all(), "invalid indicator")
            flags[metric] = values
        r.require((flags["first"] >= flags["exact"]).all(), "AR first flag")
        delta = {}
        for metric, table in flags.items():
            comparisons = {}
            for a, b in r.DIFF:
                left, right = table[:, r.ARMS.index(a)], table[:, r.ARMS.index(b)]
                comparisons[a + "_minus_" + b] = dict(
                    gains=int(np.count_nonzero(left > right)),
                    losses=int(np.count_nonzero(left < right)),
                    ties=int(np.count_nonzero(left == right)),
                )
            delta[metric] = comparisons
        expected[group] = delta
    r.require(expected == result["transitions"], "paired transition drift")
    return n


def decompose(groups, result):
    r.require(result["seed"] == 20261230 and result["draws"] == 10000, "resampling changed")
    values = []
    for label in LABELS:
        length = label.removeprefix("base")
        docs = [v for unit in groups[label] for v in unit["result"]]
        r.require(
            [(v["domain"], v["index"]) for v in docs]
            == [(d, i) for d in DOMAINS for i in range(64)],
            "invalid document order",
        )
        base = label.startswith("base")
        table = []
        for item in docs:
            cell = item[length]
            row = []
            for metric, count in (("loss", 256), ("first", 8)):
                value = cell[metric]
                row.extend([value / count] if base else [value[k] / count for k in r.ARMS])
            table.append(row)
        values.append(np.asarray(table, dtype=np.float64).reshape(4, 64, -1))
    samples = []
    for native, base in zip(values[:2], values[2:], strict=True):
        flat = np.concatenate((native, base), axis=2)
        samples.append(r.direct(flat) / 64.0)
    count = 0
    for tag, tensor in zip(
        ("4096", "16384", "short_minus_full"), [*samples, samples[0] - samples[1]], strict=True
    ):
        panel = result[tag] if tag == "short_minus_full" else result["lengths"][tag]
        for i, x in enumerate([*tensor, tensor.mean(0)]):
            target = panel["domains"][DOMAINS[i]] if i < 4 else panel["overall"]
            documents = 64 if i < 4 else 256
            r.require(
                target["documents"] == documents and target["tokens"] == 256 * documents,
                "wrong units",
            )
            for j, metric in enumerate(("loss", "first")):
                bypass, project, one, two = x[:, 4 * j : 4 * j + 4].T
                base = x[:, 8 + j]
                contrasts = {
                    "s29": base,
                    "two_minus_s29": two - base,
                    "bypass_minus_s29": bypass - base,
                    "project_minus_bypass": project - bypass,
                    "one_minus_project": one - project,
                    "two_minus_one": two - one,
                }
                r.require(target[metric].keys() == contrasts.keys(), "missing terms")
                for name, scores in contrasts.items():
                    count += r.verify(target[metric][name], scores)
    r.require(count == 180, "missing comparisons")
    return count


def recompute(packet, folders, pins):
    result = packet["results"]
    tags = ("generation",) if "linked" in result else LABELS
    r.require(
        set(packet["sources"]) == set(tags)
        and packet["seals"] == dict(zip(tags, pins, strict=True))
        and result["draws"] == 10000
        and result["seed"] == 20261230,
        "changed review",
    )
    groups = {}
    for label, root, pin in zip(tags, folders, pins, strict=True):
        source = packet["sources"][label]
        r.require(
            source["part"] == label
            and source["protocol"] == "flat-ar-depth-development-v1"
            and source["split"] == "development"
            and source["scheduled_training"] is False
            and source["arm"]
            == ("s29-flat-ar-s42" if label.startswith("base") else "s30-flat-ar-loop-s42"),
            "unexpected source",
        )
        groups[label] = r.restore(root, source, pin)
    if tags == ("generation",):
        rows = groups["generation"]
        r.require(
            [x["label"] for x in rows] == ["linked"] * 32 + ["single"] * 40, "generation roster"
        )
        return generation(rows, result)
    for group in zip(*groups.values(), strict=True):
        r.require(
            all(x["label"] == "text" and x["key"] == group[0]["key"] for x in group), "wrong pair"
        )
    native = [[v for unit in groups[label] for v in unit["result"]] for label in tags[:2]]
    return r.language(*native, result) + decompose(groups, result["decomposition"])


if __name__ == "__main__":
    cli = ArgumentParser(allow_abbrev=False)
    cli.add_argument("--aggregate", type=Path, required=True)
    cli.add_argument("--digest", required=True)
    cli.add_argument("--packets", nargs="+", type=Path, required=True)
    cli.add_argument("--complete", nargs="+", required=True)
    a = cli.parse_args()
    count = recompute(r.read(a.aggregate, a.digest), a.packets, a.complete)
    print(count, "paired estimates and intervals reproduced")
