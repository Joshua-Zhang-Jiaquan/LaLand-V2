"""Generate the descriptive tables from published graph-only peaks and fixed dimensions."""

from . import GIB, MIB, PINS, POLICIES, SEGMENT, WIDTH, WIDTHS, anchor, growth, plan, room, screen, slot, slots, tape


def render():
    a, work = anchor(), screen()
    lines = [
        "# D2 decoder retention at 4,096 positions per segment", "",
        "[Assumptions and proposed checks](README.md) · [Earlier graph control](../graph_device/TABLES.md)", "",
        "## Repeated work at 131K", "",
        f"Repeating all projections accounts for {work['projections']/work['total']:.2%} of "
        f"{work['total']/1e15:.6f} counted PFLOPs per eight-card update. Including attention "
        f"raises the fraction to {work['decoder']/work['total']:.2%}. "
        "Only the replay forward is removed in these scenarios. Derivatives remain.", "",
        "| Retained BF16 outputs | MiB per cut | GiB per row | GEMMs removed per rank | TFLOPs removed per rank | Share of update | FLOPs per retained byte |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, keys in POLICIES.items():
        cut, p = slot(keys), plan(WIDTH, keys)
        count = p["per_rank_flops"]
        lines.append(f"| {name} | {cut['payload']//MIB} | {p['row']/GIB:.3f} | "
                     f"{p['per_rank_gemms']:,} | {count/1e12:.3f} | {8*count/work['total']:.2%} | "
                     f"{cut['flops']/cut['payload']:.1f} |")
    lines += [
        "", "## Extra copies at 131K", "",
        "Each serial row reuses the same storage. Read plus write bytes below cover both rows "
        "on one rank. One copy either saves or restores. Two copies save and restore. "
        "Direct fixed addresses would require no such copies. The times are transfer hurdles "
        "at hypothetical effective read-plus-write bandwidths, with no overlap.", "",
        "| Retained | Direct GiB | One copy GiB | Two copies GiB | Two copies ms at 1 / 2 / 3 TiB/s | Two copies FLOPs per traffic byte |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, keys in POLICIES.items():
        paths = [plan(WIDTH, keys, copies=i) for i in range(3)]
        loads = [p["read_write"]/GIB for p in paths]
        times = " / ".join(f"{loads[2]*1000/(bw*1024):.2f}" for bw in (1, 2, 3))
        lines.append(f"| {name} | {loads[0]:.0f} | {loads[1]:.1f} | {loads[2]:.0f} | "
                     f"{times} | {paths[2]['per_rank_flops']/paths[2]['read_write']:.1f} |")
    lines += [
        "", "## Space available under explicit assumptions", "",
        f"Earlier graph-only reports imply {a['capacity']/GIB:.3f} GiB per card. Peak reserved "
        f"was {a['reserved']/GIB:.3f} GiB and estimated peak board use was {a['board']/GIB:.3f} GiB. "
        f"The tighter of the two caps leaves {a['slack']/GIB:.3f} GiB before growth and reserves. "
        "These are the earlier generated 131K reports. The following rows are scenarios.", "",
        "| Positions | Added weights GiB | Width growth GiB | Room GiB with 0 / 8 / 16 / 24 GiB reserve | Full-tape slots at 16 GiB reserve, at most | Full-tape fraction of decoder replays removed |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    lower = sum(tape().values())
    for width in WIDTHS:
        g = growth(width)
        weights = g.pop("additional_weights")
        rooms = " / ".join(f"{room(width, r)/GIB:.2f}" for r in (0, 8, 16, 24))
        n = width // SEGMENT
        keep = min(n, room(width)//lower)
        lines.append(f"| {width:,} | {weights/GIB:.3f} | {sum(g.values())/GIB:.3f} | {rooms} | "
                     f"{keep}/{n} | {keep/n:.2%} |")
    lines += [
        "", f"Named activations alone cost {lower/GIB:.4f} GiB per full unfused tape. "
        "The slot counts omit scratch, graph pools, gradients and any duplication. "
        "Actual capacity at longer lengths remains unknown.", "",
        "## Full row plus one staging slot", "",
        "Each cell shows required GiB, followed by the maximum slots inside the scenario "
        "with 16 GiB held for unpriced costs. A partial row would require an uncached fallback.", "",
        "| Retained | 131,072 | 262,144 | 524,288 |",
        "|---|---:|---:|---:|",
    ]
    for name, keys in POLICIES.items():
        cells = []
        for width in WIDTHS:
            p = plan(width, keys)
            cells.append(f"{p['staged']/GIB:.3f} ({slots(width, keys, room(width))}/{p['slots']})")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += ["", "No rate, allocator or numerical measurement of activation retention is included.", ""]
    for mode, pin in PINS.items():
        lines += [f"Graph {mode} SHA-256 `{pin}`", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    print(render(), end="")
