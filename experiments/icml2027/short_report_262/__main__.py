"""Render only an authenticated aggregate. No private data or ML libraries."""

from argparse import ArgumentParser
from pathlib import Path

from . import BASES, CONTROLS, GROUPS, PATHS, SLOTS
from .evidence import verify

NAMES = {
    "native_long": "262K neural, no index",
    "same_index": "262K neural, full index",
    "local": "4K neural, local index",
    "distance": "4K neural, buffered index",
    "exchange": "4K neural, exchanged index",
}
LABELS = {
    "all": "All 10,240 targets",
    "first": "320 block starts",
    "later": "9,920 later positions",
}


def fmt(v):
    return f"{v:+.6g}" if v else "0"


def interval(v):
    return f"[{fmt(v[0])}, {fmt(v[1])}]"


def row(*items):
    return "| " + " | ".join(map(str, items)) + " |"


def describe(gains, name):
    x = gains[name]
    lower, upper = x["band95"]
    sign = "lower loss" if lower > 0 else "higher loss" if upper < 0 else "inconclusive"
    return f"{fmt(x['mean'])} with a simultaneous band of {interval(x['band95'])} ({sign})"


def render(path, expected, *, publication=False):
    record, full = verify(path, expected, publication=publication)
    r = record["results"]
    rules = r["criteria"]
    parts = r["outcomes"]
    gains = parts["all"]["contrasts"]
    remote = rules["useful_beyond_131k"]
    lo, hi = gains["same_index"]["band95"]
    if lo > 0:
        interpretation = "With the index held fixed, the shorter neural path reduced loss on this panel."
    elif hi < 0:
        interpretation = "With the index held fixed, the longer neural path retained a loss advantage on this panel."
    else:
        interpretation = "With the index held fixed, the neural context comparison remains unresolved. The experiment has no equivalence margin."
    if not remote and gains["local"]["band95"][0] > 0:
        interpretation += " Expanding the index beyond 4K helped, but the evidence cannot isolate a benefit from the oldest region."
    lines = [
        "# Can a 4K neural reader use a 262K continuation index?",
        "",
        (
            "**Public cross-check complete.** The [four-reader record](../window_gain/evidence/windows-11650.json) reproduces the neural input binding and both GPU means."
            if full
            else "**Interim audit only.** The four-reader record is pending. The neural input binding and GPU means still need that cross-check."
        ),
        "",
        "Cycle-four F2 at step 11,650 used two queries and its learned pointer throughout. The focal path combines a 4,096-token neural window with a 262,144-token continuation index. Gains are control minus focal negative log likelihood in nats per target. Positive values favor the focal path.",
        "",
        "## What changed",
        "",
        f"- Against native 262K prediction the gain was {describe(gains, 'native_long')}.",
        f"- With the full index fixed, shortening the neural window gave {describe(gains, 'same_index')}.",
        f"- With the neural window fixed at 4K, expanding the index from 4K to 262K gave {describe(gains, 'local')}.",
        f"- **All five simultaneous lower bounds above zero** — {'yes' if rules['all_five'] else 'no'}.",
        f"- **Evidence for useful entries beyond 131K** — {'both controls passed on this panel' if remote else 'the two required comparisons did not both pass'}. Against the last 131,328 tokens the gain was {describe(gains, 'distance')}. Against replacement of the earliest 130,816 tokens it was {describe(gains, 'exchange')}.",
        "",
        interpretation,
        "",
        "The neural writer processed 3,840 or 261,888 prompt positions. The focal index still ingests the full history and both neural paths score 256 targets per history. The 68.2× prompt-length ratio gives no measured latency, memory or energy saving.",
        "",
        "## Paired effects",
        "",
        "Each of 20 reciprocal pairs contributes equally. The 10,000 draws resample whole pairs within language, ten English and ten Chinese per draw (PCG64 seed 42). The 95% simultaneous bands use the 95th percentile of the largest absolute centered error across five comparisons separately in each slot group. Only the all-target bands determine the two conclusions above.",
        "",
        "Pair counts show positive, negative and tied gains. The final two columns remove up to three pairs with the largest strictly positive gains and average the remaining pairs. This sensitivity check cannot change the decision. Comparisons use unrounded values.",
        "",
    ]
    for slot in SLOTS:
        lines += [
            f"### {LABELS[slot]}",
            "",
            "| Control | Gain | Paired 95% CI | Simultaneous 95% band | English | Chinese | Pairs + / − / = | Median | Removed | Remaining mean |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for name in CONTROLS:
            v = parts[slot]["contrasts"][name]
            signs = " / ".join(str(v[k]) for k in ("positive", "negative", "tied"))
            lines.append(
                row(
                    NAMES[name],
                    fmt(v["mean"]),
                    interval(v["ci95"]),
                    interval(v["band95"]),
                    *(fmt(v["by_domain"][d]) for d in GROUPS),
                    signs,
                    fmt(v["median"]),
                    v["removed"],
                    fmt(v["without_largest"]),
                )
            )
        lines.append("")
    lines += [
        "## Loss by path",
        "",
        "Native includes the trained pointer. Each other path adds the same causal posterior. The exchanged index uses the partner’s opening while neural inputs stay fixed. Each 32-token block contributes one start and 31 later positions.",
        "",
        "| Neural | Index | Mean NLL | Paired 95% CI | English | Chinese | Block start | Later |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for path in PATHS:
        base, scope = path.split(".")
        v = parts["all"]["paths"][path]
        lines.append(
            row(
                "4K" if base == "short" else "262K",
                scope,
                f"{v['mean']:.6f}",
                "[%.6f, %.6f]" % tuple(v["ci95"]),
                *(f"{v['by_domain'][d]:.6f}" for d in GROUPS),
                *(f"{parts[s]['paths'][path]['mean']:.6f}" for s in SLOTS[1:]),
            )
        )
    lines += [
        "",
        "## Where the sparse choices changed",
        "",
        "Counts are target sites. The first three comparisons count changes in normalized successor probabilities relative to the full index. The last two count sites with a winning successor at least 131,073 tokens back in the exchanged region, then sites where such a successor matches the target. Tied postings can agree on a token. A shorter crop can also clip the key of a retained successor.",
        "",
        "| Language | Targets | Local | Buffer | Exchange | Remote winner | Correct remote winner |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for lang in ("all", *GROUPS):
        counts = r["counts"][lang]
        lines.append(
            row(
                lang.title(),
                10240 if lang == "all" else 5120,
                *(
                    counts[k]
                    for k in (
                        "changed_local",
                        "changed_buffer",
                        "changed_exchange",
                        "any_remote",
                        "true_remote",
                    )
                ),
            )
        )
    lines += [
        "",
        "## Numerical check and scope",
        "",
        "The comparisons above use CPU BF16 predictions on identical targets. The stored native GPU means provide an implementation check. Absolute errors below use 40 per-history loss differences.",
        "",
        "| Neural | CPU | GPU | CPU minus GPU | Mean absolute | Maximum absolute |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for base in BASES:
        x = r["native"][base]
        lines.append(
            row(
                "4K" if base == "short" else "262K",
                f"{x['cpu']:.7f}",
                f"{x['gpu']:.7f}",
                fmt(x["mean_cpu_minus_gpu"]),
                f"{x['mean_abs']:.6g}",
                f"{x['max_abs']:.6g}",
            )
        )
    lines += [
        "",
        "The [coverage audit](../donor_65/coverage.json) finds no individual member spanning 65,536 prior tokens plus 256 targets. Remote matches here cross packed member boundaries. Repetition, near duplicates and preprocessing may explain a gain. These repeatedly examined constructed development histories measure continuation likelihood. They cannot establish integration of distant facts in a continuous document or justify model selection, training changes or access to held-out data.",
        "",
        "The [protocol](../short_reader_262/DESIGN.md) covers one seed and one checkpoint. The [boundary](../boundary_snapshot/evidence/F2-11650.json) and [decision](../gate_margins/evidence/F2-11650.json) include the additional 131K check. The aggregate records eight future-label perturbations. The [public verifier](README.md) checks identities and arithmetic. Replay of postings, predictions, clipping and uncertainty from individual pairs requires the private capture.",
        "",
        f"Aggregate SHA-256 `{expected}`",
    ]
    return "\n".join(lines) + "\n"


def main():
    cli = ArgumentParser(
        prog="python -BS -m short_report_262", description=__doc__, allow_abbrev=False
    )
    cli.add_argument("aggregate", type=Path)
    cli.add_argument("--sha256", required=True, help="independent aggregate witness")
    cli.add_argument("--publication", action="store_true", help="require four-reader evidence")
    args = cli.parse_args()
    try:
        print(render(args.aggregate, args.sha256, publication=args.publication), end="")
    except (OSError, ValueError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
