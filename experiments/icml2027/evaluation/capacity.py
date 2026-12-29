"""Metadata-only feasibility audit. No model, corpus tokens, split payload or task cases."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re

from data import STAGES, bundle_path, bundles, check, read, sha

CAPS = tuple(s[0] for s in STAGES)
INVENTORY = "bf70033b4fef221b14537149dc092c686fe650ccf1ccb6ab592c8001d003486e"
LONG_DEV = "48e2eef6d7a2ee5e257f5d14064535de99a4c039ae50f07c92a72bc409c75fbb"
PROVENANCE = "5ccabaa6f8efa3f216b2c78db66f5e633677cebe13985f61ea915529aca96fc4"
INDEX = "427bbdfdbc436f158eabdcffd3b57c464ed445067187e55d5919326d818aac30"
PANEL_META = "2d203177c73d1f49d56d50722600a3195ca4a0378b448fb672ece62fa7239f5d"
LANGUAGES = {"en_cc": "english", "zh_cc": "chinese"}
DOC = re.compile(rb'"doc"\s*:\s*"(\d+)-\d+"')


def touched_groups(root):
    """Entire source groups touched by any continuation or constructed development row."""
    paths = [bundle_path(root, start) for start, *_ in bundles()]
    commitment = hashlib.sha256(
        "".join(sha(p / "release.json") for p in paths).encode()
    ).hexdigest()
    check(
        commitment == INVENTORY and sha(root / "long-dev/release.json") == LONG_DEV,
        "changed release",
    )
    touched = set()
    for path in [*paths[1:], root / "long-dev"]:
        raw = (path / "rows.json").read_bytes()
        check(
            hashlib.sha256(raw).hexdigest() == read(path / "release.json")["rows"],
            "changed metadata",
        )
        matches = DOC.findall(raw)
        check(len(matches) == raw.count(b'"doc"') > 0, "unexpected continuation metadata")
        touched.update(int(v) for v in set(matches))
    return touched


def longest_first(counts, limit=200):
    """A document assigned to a longer cohort cannot fill a shorter cohort too."""
    used = 0
    assignment = {}
    for cap in reversed(CAPS):
        count = counts[str(cap)]
        check(count >= used, "nonmonotone capacity")
        n = min(count - used, limit)
        assignment[str(cap)] = n
        used += n
    return assignment


def summarize_shards(shards, unresolved):
    fields = [*(str(n) for n in CAPS), "short_positions"]
    check(unresolved >= 0, "negative unresolved count")
    totals = {}
    for key in fields:
        values = sorted((row[key] for row in shards), reverse=True)
        totals[key] = sum(values[unresolved:])
    short = totals.pop("short_positions")
    # Only use source documents shorter than 16K for constructed streams.
    # Discard the unused tail of each final source document at every stream boundary.
    required = 200 * sum(CAPS)
    conservative = required + 200 * len(CAPS) * (min(CAPS) - 1)
    return dict(
        natural_eligible_by_minimum_length=totals,
        natural_disjoint_capacity=longest_first(totals),
        short_positions=short,
        constructed_target=required,
        constructed_with_tail_allowance=conservative,
        metadata_sufficient=short >= conservative,
    )


def audit(root):
    import pyarrow.parquet as pq

    raw = root.parent / "hl-pilot-fe920d6/raw/provenance.json"
    panel = root.parent / "hl-round2/panel/private.json"
    check(sha(raw) == PROVENANCE and sha(panel) == PANEL_META, "lineage")
    ref = read(raw)
    index = Path(ref["stage"])
    check(sha(index) == ref["index_digest"] == INDEX, "source index")
    avoid = (
        set(ref["excluded_paths"])
        | {x[3] for x in ref["ranges"]}
        | {x["path"] for x in read(panel)}
    )
    unresolved = read(root.parent / "hl-next16/selected/release.json")["shards"]
    check(unresolved == 167, "unexpected prior release size")
    pf = pq.ParquetFile(index)
    check(
        pf.schema.names == ["unit_dir", "offset", "length", "n_target", "source"],
        "unexpected schema",
    )
    used = touched_groups(root)
    check(min(used) >= 0 and max(used) < pf.num_row_groups, "invalid source group")
    stats = {}
    for i in range(pf.num_row_groups):
        group = pf.metadata.row_group(i)
        path, _, length, target, source = [group.column(k).statistics for k in range(5)]
        if (
            path.min == path.max
            and source.min == source.max
            and source.min in LANGUAGES
            and target.min == target.max == 0
            and length.max >= 1024
            and path.min + "/tokens.u32" not in avoid
        ):
            stats[i] = LANGUAGES[source.min], path.min
    blocked = {name for i, (_, name) in stats.items() if i in used}
    counts = {lang: defaultdict(lambda: defaultdict(int)) for lang in LANGUAGES.values()}
    for i, (lang, name) in stats.items():
        # The only data column read is the pre-split source document length.
        lengths = pf.read_row_group(i, columns=["length"], use_threads=False)[0].to_numpy()
        lengths = lengths[(lengths >= 1024) & (lengths <= 1048576)]
        dst = counts[lang][name]
        for n in CAPS:
            dst[str(n)] += int((lengths >= n).sum())
        dst["short_positions"] += int(lengths[lengths < min(CAPS)].sum())
    result = {}
    for lang, shards in counts.items():
        available = [row for path, row in shards.items() if path not in blocked]
        result[lang] = dict(
            pilot_eligible_shards=len(shards),
            untouched_shards=len(available),
            pilot_eligible=summarize_shards(list(shards.values()), 0),
            untouched=summarize_shards(available, 0),
            worst_case_screen_exclusion=summarize_shards(available, unresolved),
        )
    return dict(
        source_index=INDEX,
        training_inventory=INVENTORY,
        prior_shards_unresolved=unresolved,
        status="metadata only, content and overlap audit pending",
        languages=result,
    )


def allocation(records, *, audit_sha256, count=200):
    """Propose a deterministic private allocation using audited metadata only.

    The caller supplies only records cleared by an independent contamination and
    provenance audit. Existing source or family duplicates fail closed. A source is
    never split across trials. A proposed allocation is not a locked release.
    """

    def encode(value):
        return hashlib.sha256(
            json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()

    def valid(h):
        return isinstance(h, str) and bool(re.fullmatch(r"[0-9a-f]{64}", h))

    check(valid(audit_sha256) and type(count) is int and 1 <= count <= 200, "allocation inputs")
    pools = {lang: [] for lang in LANGUAGES.values()}
    seen = set()
    families = set()
    for item in records:
        source, family, lang, size = (item[k] for k in ("source", "family", "domain", "length"))
        check(
            valid(source)
            and valid(family)
            and source not in seen
            and family not in families
            and lang in pools
            and type(size) is int
            and 1024 <= size <= 1048576,
            "ambiguous source",
        )
        seen.add(source)
        families.add(family)
        pools[lang].append(dict(source=source, family=family, length=size))
    natural = []
    streams = []
    eligible = {}
    for lang, pool in pools.items():
        order = sorted(pool, key=lambda x: encode(["independent-v1", lang, x["source"]]))
        eligible[lang] = {str(n): sum(x["length"] >= n for x in order) for n in CAPS}
        used = set()
        for n in reversed(CAPS):
            chosen = [r for r in order if r["length"] >= n and r["family"] not in used][:count]
            for r in chosen:
                natural.append(dict(domain=lang, span=n, start=r["length"] - n, **r))
                used.add(r["family"])
        short = iter(r for r in order if r["length"] < min(CAPS))
        for n in CAPS:
            for _ in range(count):
                remain = n
                parts = []
                while remain:
                    item = next(short, None)
                    check(item is not None, "insufficient independent short documents")
                    take = min(remain, item["length"])
                    parts.append(dict(**item, take=take))
                    remain -= take
                streams.append(dict(domain=lang, span=n, parts=parts))
    plan = dict(
        protocol="independent-v1",
        audit=audit_sha256,
        eligible=eligible,
        natural=natural,
        constructed=streams,
    )
    return dict(**plan, sha256=encode(plan))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    print(json.dumps(audit(parser.parse_args().data), indent=2, sort_keys=True))
