"""Reconstruct every public count from the frozen aggregate. Standard library only."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from . import RESULT, encode, payload, record, require, source

CODE = "4657a822eb56f8c9ef2411cf5e1f5c59b18d63deec0f075a130eb72e48c4a880"


def totals(d):
    streams = list(d["streams"].values())
    packed = d["parent"]=="backoff_state"
    n = 80 if packed else 16
    starts = d["width"]-256
    def count(k):
        return sum(item.get(k,0) for item in streams)
    def votes(kind):
        return sum(count(f"{kind}_votes_{j}") for j in (1,2,3))
    lookups = count("reference_queries")
    queries = count("compact_queries")
    require(count("build_pairs")==n and count("prefill_ids")==starts*n
            and count("appends")==256*n==lookups+count("closed")
            and count("cursor_checks")==257*n, "inconsistent positions")
    require(queries==count("scan_checks")==count("ordered_checks")
            and queries==lookups+count("reference_crops")
            and (not packed or queries==8390*4)
            and votes("crop")<=votes("full")<=12*lookups, "inconsistent postings")
    mem = d["storage_bytes"]
    require(mem["reference_arrays"]==40*starts-72
            and mem["compact_arrays"]==12*524288+4*524288
            and mem["compact_control"]+mem["compact_output"]==116, "storage mismatch")
    return dict(builds=n, positions=n*d["width"], appends=count("appends"),
                closed=count("closed"), prefill=count("prefill_ids"), checked=count("cursor_checks"),
                lookups=lookups, queries=queries, votes=votes("full")+votes("crop"))


def verify(path, expected, repeat=None):
    raw = payload(Path(path))
    require(sha256(raw).hexdigest()==expected, "wrong receipt SHA-256")
    if repeat is not None:
        require(not Path(path).samefile(repeat) and payload(Path(repeat))==raw,
                "need a separate byte-identical repeat")
    d = json.loads(raw)
    require(type(d) is dict and type(d.get("parent")) is str and d["parent"] in RESULT
            and d.get("implementation")==CODE, "unknown study or program")
    name = d["parent"]
    # Exact canonical bytes also reject duplicate fields, numeric aliases and extra details.
    require(raw==encode(record(name,source(name),d.get("build"))),
            "code commitments, parent, count or storage discrepancy")
    totals(d)
    return d


def render(path, expected, repeat=None):
    d = verify(path,expected,repeat)
    t, mem = totals(d), d["storage_bytes"]
    packed = d["parent"]=="backoff_state"
    scope = ("40 F2 development histories at 524,288 positions, each intact and "
             "with an exchanged opening" if packed else
             "16 ordinary development texts at 4,096 positions, sharing postings "
             "across the four students and Qwen3.5-4B")
    lines = [
        "# Compact short-key replay at "+("524K" if packed else "4K"), "",
        "[Protocol](DESIGN.md) · [Reproduction](README.md) · "
        f"[Earlier aggregate](../{d['parent']}/result.json)", "",
        f"The compact replay reproduced the earlier JSON byte for byte on {scope}. "
        f"All {t['queries']:,} compact queries agreed with the reference and a visible-prefix "
        f"scan. They returned {t['votes']:,} ordered votes across the three key lengths.", "",
        ("A separate supplied receipt was byte-identical." if repeat is not None
         else "The checker received one witnessed receipt."), "",
        "## Coverage", "",
        "| Stream | Index pairs | Views checked | Queries | Length 1 votes | Length 2 votes | Length 3 votes |",
        "|---|---:|---|---:|---:|---:|---:|"]
    for label, item in d["streams"].items():
        for kind in (("full","crop") if packed else ("full",)):
            builds = f"{item['build_pairs']}" if kind=="full" else "same"
            vs = " | ".join(f"{item[f'{kind}_votes_{j}']:,}" for j in (1,2,3))
            lines.append(f"| {label} | {builds} | {kind} | {item['reference_queries']:,} | {vs} |")
    if packed:
        lines += ["", "Crop keeps key starts at or beyond 258,048. The direct cropped query "
                  "must agree with filtering the NumPy postings and scanning the cropped "
                  "visible IDs. Both openings must produce the same cropped forecast inputs. "
                  "These duplicate checks add no independent examples."]
    lines += ["", f"One fresh library build served {t['builds']:,} pairs of index instances. "
              f"Each implementation processed {t['positions']:,} positions, including "
              f"{t['prefill']:,} prefill IDs and {t['appends']:,} subsequent appends. "
              f"There were {t['checked']:,} cursor comparisons. The four-ID gate skipped short "
              f"keys on {t['closed']:,} steps and permitted {t['lookups']:,} full lookups. "
              "Every lookup compares all three ordered lists, including empty lists and duplicates.",
              "", "## Storage per index", "",
              "| Component | Bytes |", "|---|---:|",
              f"| NumPy prefill and sorted arrays | {mem['reference_arrays']:,} |",
              f"| C++ arrays | {mem['compact_arrays']:,} |",
              f"| C++ control fields | {mem['compact_control']} |",
              f"| Reusable result buffer | {mem['compact_output']} |", "",
              "The C++ arrays always reserve 8 MiB. " +
              ("This reduces array payload at this width." if packed else
               "This increases array payload at this width.") +
              " Python objects, dynamic suffix maps, inputs, temporary copies, scans, sorting, "
              "the loaded library and allocator overhead are excluded. This is an identity and "
              "layout check. It gives no estimate of peak memory, latency or model quality. "
              "Hash collisions can still force long chains.", "",
              "## Commitments", "",
              "- Earlier result SHA-256 " + d["reproduced_sha256"],
              "- Replay program SHA-256 " + d["implementation"],
              "- Compiler executable SHA-256 " + d["build"]["compiler"],
              "- Fresh library SHA-256 " + d["build"]["library"],
              "- Receipt SHA-256 " + expected]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = ArgumentParser(allow_abbrev=False)
    parser.add_argument("path",type=Path)
    parser.add_argument("--sha256",required=True)
    parser.add_argument("--repeat",type=Path)
    args = parser.parse_args()
    print(render(args.path,args.sha256,args.repeat))
