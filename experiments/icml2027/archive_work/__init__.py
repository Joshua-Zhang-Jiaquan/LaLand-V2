"""Closed-form payload and matrix counts for one MAIN-COMPACT-KEY request."""

__all__ = ["budget", "render"]

_LENGTHS = (16384, 262144, 524288)
_LOCAL, _WIDTH, _TARGETS, _BLOCK = 4096, 640, 256, 32
_ADDRESS = _TARGETS + 2
_METHODS = ("RA", "RL", "D", "Time", "Cluster", "TimeAll", "ClusterAll", "Global")
_GROUPS = (("RA",), ("RL",), ("D",), ("Time", "Cluster"), ("TimeAll", "ClusterAll"),
           ("Global",))


def _product(queries, keys, length):
    dots = queries * keys
    return dict(queries=queries, keys=keys, dots=dots, macs=dots*_WIDTH,
                macs_vs_ra=keys/length, key_bytes_if_fp32=keys*_WIDTH*4)


def _scan(queries, positions, block):
    # Count the entire logical logit rectangle, including masked positions.
    cells = queries * positions
    return dict(positions=positions, cells=cells, fp32_bytes=cells*4,
                blocks=queries//block, block_rows=block, block_cells=block*positions,
                block_fp32_bytes=block*positions*4,
                visible_target_pairs=_TARGETS*(positions-_TARGETS)+_TARGETS*(_TARGETS-1)//2)


def _method(name, length, centers):
    old = length-_LOCAL
    packed = name in ("Time", "Cluster", "TimeAll", "ClusterAll")
    global_mean = name == "Global"
    exact = old if name in ("RA", "D") else 0
    representatives = centers if packed else int(global_mean)
    older_vectors = exact+representatives
    selector = (2*old+7)//8 if packed else 0
    surprise = old if packed or global_mean else 0
    earlier = older_vectors*_WIDTH*2
    archive = earlier+selector+surprise
    local = _LOCAL*_WIDTH*2
    ids = 4*length
    retained = ids+local+archive
    payload = dict(ids=ids, local_bf16=local, older_bf16=earlier, selectors=selector,
                   surprise=surprise, archive=archive, retained=retained)

    # The two products may have different key counts. The opportunity pass
    # always consumes a separate set of queries, including on identical keys.
    all_opportunities = name in ("RA", "TimeAll", "ClusterAll")
    address = _product(_ADDRESS, _LOCAL+older_vectors, length)
    opportunity = _product(_TARGETS, _LOCAL+older_vectors if all_opportunities else _LOCAL, length)
    macs = address["macs"]+opportunity["macs"]
    full = (_ADDRESS+_TARGETS)*length*_WIDTH
    return dict(older_exact_keys=exact, centers=representatives, storage_bytes=payload,
                archive_vs_ra=archive/(old*_WIDTH*2), retained_vs_ra=retained/(ids+length*_WIDTH*2),
                address=address, opportunity=opportunity, similarity_macs=macs, macs_vs_ra=macs/full,
                address_logits=_scan(_ADDRESS, _LOCAL if name == "RL" else length, _ADDRESS),
                opportunity_logits=_scan(_TARGETS, length if all_opportunities else _LOCAL, _BLOCK))


def budget():
    """Return a fresh JSON-safe ledger. Ratios use RA at the same context length."""
    requests = {}
    alternative = {}
    for length in _LENGTHS:
        old = length-_LOCAL
        # Preserve the 16K center density for the main extrapolation.
        centers = old//32
        cases = {m: _method(m, length, centers) for m in _METHODS}
        requests[str(length)] = dict(positions=length, older_positions=old, local_positions=_LOCAL,
                                     earlier_id_bytes=4*old, prompt_positions=length-_TARGETS,
                                     methods=cases)
        if length != _LENGTHS[0]:
            alternative[str(length)] = {m: _method(m, length, 384)
                                        for m in ("Time", "Cluster", "TimeAll", "ClusterAll")}
    return dict(width=_WIDTH, targets=_TARGETS, address_queries=_ADDRESS,
                opportunity_queries=_TARGETS, opportunity_block_rows=_BLOCK,
                selector_bits_per_old_position=2, surprise_bytes_per_old_position=1,
                older_positions_per_center=32, requests=requests, fixed_384_alternative=alternative,
                scope="Analytical storage and two similarity products for one request per path.",
                limits=[
                    "All paths retain the entire uint32 ID tape. The archive column excludes IDs.",
                    "Building compressed keys still needs earlier neural states and surprise "
                    "computation. Center construction, selection and packing are outside these MACs.",
                    "The compressed address pass still scans all earlier positions. The All "
                    "variants also expand opportunity scores across the entire history.",
                    "The counts exclude scalar expansion, masking, aggregation, lexical indexing, "
                    "projections, vocabulary work, weights, model state and allocator overhead.",
                    "These figures establish neither peak memory nor inference speed or quality."
                ])


def _table(out, headings, records):
    def line(values):
        return "| " + " | ".join(map(str, values)) + " |"
    out.extend([line(headings), line(["---"]+["---:"]*(len(headings)-1))])
    out.extend(line(row) for row in records)
    out.append("")


def _rows(cases):
    for group in _GROUPS:
        if group[0] in cases:
            yield " / ".join(group), cases[group[0]]


def _tables(out, request):
    cases = request["methods"]
    base = cases["RA"]["storage_bytes"]
    out.extend([f"Every path keeps {base['ids']:,} ID bytes, including "
                f"{request['earlier_id_bytes']:,} older ID bytes, and "
                f"{base['local_bf16']:,} local BF16 key bytes. The older archive adds "
                "its BF16 vectors, packed selectors and surprise bytes. The retained total "
                "counts each buffer once.", "", "**Retained payload in bytes**", ""])
    _table(out, ("Path", "Old vectors", "Old BF16", "Selectors", "Surprise", "Archive",
                 "Archive / RA", "Retained", "Retained / RA"),
           ((name, f"{m['older_exact_keys']+m['centers']:,}", f"{b['older_bf16']:,}",
             f"{b['selectors']:,}", f"{b['surprise']:,}", f"{b['archive']:,}",
             f"{m['archive_vs_ra']:.6f}", f"{b['retained']:,}", f"{m['retained_vs_ra']:.6f}")
            for name, m in _rows(cases) for b in (m["storage_bytes"],)))
    out.extend(["**Independent similarity products**", ""])
    _table(out, ("Path", "Address dots", "Address MACs", "Opportunity dots",
                 "Opportunity MACs", "Total MACs", "Total / RA"),
           ((name, f"{m['address']['dots']:,}", f"{m['address']['macs']:,}",
             f"{m['opportunity']['dots']:,}", f"{m['opportunity']['macs']:,}",
             f"{m['similarity_macs']:,}", f"{m['macs_vs_ra']:.6f}")
            for name, m in _rows(cases)))
    out.extend(["**Position scores after expansion**", ""])
    groups = (("RA / TimeAll / ClusterAll", "RA"), ("RL", "RL"),
              ("D / Time / Cluster / Global", "D"))
    _table(out, ("Path", "Address cells", "Address FP32 bytes", "Opportunity cells",
                 "One 32-row block in FP32 bytes", "Visible address pairs", "Visible opportunity pairs"),
           ((label, f"{a['cells']:,}", f"{a['fp32_bytes']:,}", f"{o['cells']:,}",
             f"{o['block_fp32_bytes']:,}", f"{a['visible_target_pairs']:,}",
             f"{o['visible_target_pairs']:,}")
            for label, key in groups
            for a, o in ((cases[key]["address_logits"], cases[key]["opportunity_logits"]),)))


def render():
    """Format the arithmetic ledger as deterministic Markdown without any file access."""
    s = budget()
    out = ["# Analytical cost of compact historical keys", "", s["scope"], "",
           "Each history ends with 4,096 local keys, including the 256 scored positions. "
           "A key or center has 640 BF16 coordinates. Each dot product costs 640 "
           "multiply-accumulates (MACs). Count 258 address queries including two lag rows "
           "and 256 opportunity queries independently, even when both use the same keys. "
           "Ratios divide a path's count by RA at the same length.", "",
           "- RA uses exact keys for both products. RL restricts both to local keys. "
           "D keeps exact full addresses and local opportunities.",
           "- Time and Cluster use 384 historical centers at 16K. Each older position carries "
           "a packed two-bit selector and one surprise byte. TimeAll and ClusterAll also use "
           "the centers for opportunities. Grouped methods have equal counted work.",
           "- Global uses one historical mean vector, one surprise byte per older position, "
           "no selectors and local opportunities.", "",
           "Logical score cells include masked entries. Visible pairs sum the strictly "
           "earlier positions for the 256 targets, excluding the two lag queries. FP32 "
           "figures illustrate a full address buffer and one of eight 32-row opportunity "
           "blocks. Keep these separate from the retained payload.", ""]
    for length, r in s["requests"].items():
        kind = "Reference geometry" if length == "16384" else "Analytical extrapolation"
        out.extend([f"## {kind} at {r['positions']:,} positions", "",
                    f"The older segment has {r['older_positions']:,} positions. "
                    "Time and Cluster use one center per 32 older positions.", ""])
        _tables(out, r)
    out.extend(["## Sensitivity to the number of centers", "",
                "If the older segment keeps exactly 384 centers at longer lengths, the "
                "matrix products stay at their 16K counts. The packed selectors, surprise "
                "bytes, ID tape and expanded score cells still grow with history length. "
                "This alternative assumes the grouping changes to fit that fixed count.", ""])
    _table(out, ("Path", "Positions", "Archive bytes", "Retained bytes", "Total MACs", "Total / RA"),
           ((name, f"{int(length):,}", f"{m['storage_bytes']['archive']:,}",
             f"{m['storage_bytes']['retained']:,}", f"{m['similarity_macs']:,}",
             f"{m['macs_vs_ra']:.6f}")
            for length, cases in s["fixed_384_alternative"].items() for name, m in _rows(cases)))
    out.extend(["## Limits", "", *("- "+note for note in s["limits"]), ""])
    return "\n".join(out)
