"""Align identical suffixes, controlled probes and linked documents between cells."""

from collections import defaultdict
import numpy as np
from .effects import check

LANG = ("english", "chinese", "math", "qa")
TASKS = ("math", "related", "span", "update")


def language(rows):
    keys = []
    data = []
    for domain in LANG:
        group = [r for r in rows if r["domain"] == domain]
        check(len(group) == 64 and len({r["id"] for r in group}) == 64, "wrong natural stratum")
        for r in group:
            check(r["tokens"] == 256 and r["bytes"] > 0 and r["span"] == 16384, "wrong suffix")
            keys.append((domain, r["id"], r["source"], r["suffix"], r["bytes"]))
        data.append([[r["short"]["nll"], r["long"]["nll"]] for r in group])
    check(len(rows) == 256, "unregistered language")
    return keys, np.asarray(data, dtype=float)


def binary(value):
    check(value in (0, 1), "nonbinary outcome")
    return int(value)


def probes(rows):
    tab = {(r["domain"], r["id"]): r for r in rows}
    check(
        len(rows) == 40 and set(tab) == {(d, i) for d in LANG[:2] for i in range(20)},
        "wrong probe inventory",
    )
    keys = []
    values = []
    for d in LANG[:2]:
        domain = []
        for j in range(20):
            r = tab[d, j]
            keys.append((d, j, r["source"], r["span"], r["gap"]))
            domain.append(binary(r["exact"]) - binary(r["removed"]))
        values.append(domain)
    return keys, np.asarray(values, dtype=float)


def linked(block):
    check(
        block["split"] == "development" and not block["oracle"] and not block["head_off"],
        "wrong linked panel",
    )
    groups = defaultdict(list)
    keys = []
    seen = set()
    for item in block["records"]:
        ident = (item["domain"], item["id"])
        g = (item["domain"], item["task"])
        check(ident not in seen and len(item["answers"]) == 16, "unpaired linked document")
        seen.add(ident)
        exact = 0
        loss = 0.0
        n = 0
        pages = 0
        layout = []
        for j, q in enumerate(item["answers"]):
            check(
                q["query"] == j and "oracle" not in q and q["pages"] > 0 and q["tokens"] > 0,
                "wrong linked task",
            )
            v = q["learned"]
            exact += binary(v["exact"])
            n += q["tokens"]
            pages += q["pages"]
            loss += v["causal_nll"] * q["tokens"]
            layout.append((j, q["tokens"], q["pages"]))
        keys.append((ident, g, item["fingerprint"], layout))
        groups[g].append([exact / 16, loss / n, n, pages])
    check(
        set(groups) == {(d, t) for d in LANG[:2] for t in TASKS}
        and all(len(x) == 4 for x in groups.values()),
        "unregistered linked strata",
    )
    scores = np.asarray([groups[k] for k in sorted(groups)], dtype=float)
    check(scores[:, :, 2].sum() == 1999 and scores[:, :, 3].sum() == 768, "linked task totals")
    return (block["bindings"], block["protocol"], block["tokenizer"], keys), scores


def align(rows, *, answers):
    fingerprint = None
    natural = []
    generated = []
    net = []
    for r in rows:
        check(r["span"] == 16384 and r["split"] == "development", "only native 16K development")
        ids, values = language(r["rows"])
        key = [r["tokenizer"], r["panel"], r["protocol"], ids]
        check(abs(values[..., 1].mean() - r["causal"]) < 1e-9, "NLL accounting")
        natural.append(values)
        if answers:
            check(r["retrieve"], "missing answer panel")
            pid, probe = probes(r["trials"])
            lid, linked_rows = linked(r["linked"])
            key.extend([pid, lid])
            totals = r["linked"]["overall"]["learned"]
            check(
                abs(linked_rows[..., 0].mean() - totals["exact"]) < 1e-10
                and abs(
                    np.average(linked_rows[..., 1], weights=linked_rows[..., 2])
                    - totals["causal_nll"]
                )
                < 1e-9,
                "linked accounting",
            )
            generated.append(linked_rows)
            net.append(probe)
        if fingerprint is None:
            fingerprint = key
        check(key == fingerprint, "unmatched examples across factorial cells")
    v = np.stack(natural)
    out = {"long_nll": (v[..., 1], None, 77), "short_nll": (v[..., 0], None, 77)}
    if answers:
        z = np.stack(generated)
        out.update(
            exact=(z[..., 0], None, 42),
            linked_nll=(z[..., 1], z[0, ..., 2], 42),
            probe_net=(np.stack(net), None, 42),
        )
    return out
