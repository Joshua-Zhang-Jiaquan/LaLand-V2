"""Verify public endpoint receipts, then render the frozen short-reader comparison."""

from argparse import ArgumentParser
from pathlib import Path
import re
from runpy import run_path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
# Run as a script without importing either model package.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from boundary_snapshot.report import report as boundaries
from gate_margins.table import BASE, TICKET, link
from short_report_262 import (
    BASES,
    CONTROLS,
    GROUPS,
    PATHS,
    SLOTS,
    keys,
    near,
    require,
    verify_results,
)
from short_report_262.__main__ import LABELS, fmt, interval, row
from short_report_262.evidence import (
    FIRST,
    MODEL,
    digest,
    exact,
    file_hash,
    hashes,
    pin,
    read,
)

DESIGN = "f17e28c04086b98b0bd5be77f04f10d4bd6bf5034eba669c2ace35f25f5dec4f"
PARENT = "d407908be00d520dcf89fb03146936cf889d359efbcd7e07c75a6dbcd2a8bbf0"
LENGTH = "85c8d869ba43139cb6bb98cd7550462cec09a125197b1e16e53076abbfcdcdd3"
STAGES = {11650: 262144, 11778: 524288}
IDENTITY = dict(
    arm="F2",
    step=11778,
    positions=10**10,
    seed=42,
    split="development",
    population="constructed",
    precision="cpu-bf16",
)
GEOMETRY = dict(
    width=524288,
    local=4096,
    buffer=266240,
    exchange=258048,
    targets=256,
    minimum_distance=265985,
)
SCHEDULE = dict(
    full=524288,
    crop=262144,
    recent_guard=4096,
    exchanged=258048,
    targets=256,
    minimum_index_distance=265985,
    intervening=265984,
    page_offset=16384,
)
LABEL = {
    "native_long": "524K neural, native",
    "same_index": "524K neural, full index",
    "local": "4K neural, local index",
    "distance": "4K neural, buffer index",
    "exchange": "4K neural, exchanged index",
}


def implementations(torch):
    """Rebuild the two recorder fingerprints and the historical cycle-four identity."""
    for package, expected in (
        ("short_endpoint", DESIGN),
        ("remote_endpoint", PARENT),
        ("remote_length", LENGTH),
    ):
        require(file_hash(ROOT / package / "DESIGN.md") == expected, "changed protocol")
    prior = digest(
        [
            file_hash(ROOT / "source_131/run.py"),
            file_hash(ROOT / "source_131/DESIGN.md"),
            *hashes(
                (
                    "source_131/__init__",
                    "source_131/analysis",
                    "source_131/inputs",
                    "source_131/roster",
                    "source_131/observation",
                    "source_far/observation",
                    "donor_65/score",
                    "copy_state/dense",
                    "remote_cues/__main__",
                    "remote_cues/intervention",
                    "window_gain/__main__",
                    "cycle_four_audit/gates",
                    "evaluation/development",
                    "window_gain/__init__",
                )
            ),
        ]
    )
    source = digest(
        [
            PARENT,
            prior,
            *hashes(
                (
                    "remote_endpoint/run",
                    "remote_endpoint/__init__",
                    "remote_endpoint/eligibility",
                    "matched_remote/observation",
                    "matched_remote/__init__",
                    "scope_pages/__init__",
                    "architecture/lexical",
                    "confirmation_training/binding",
                    "distant_sums/custody",
                    "distant_sums/reader",
                    "donor_65/members",
                    "remote_effect/__init__",
                    "remote_effect/check",
                )
            ),
        ]
    )
    code = digest(
        hashes(
            (
                "short_endpoint/__init__",
                "short_endpoint/__main__",
                "short_endpoint/local",
                "remote_length/run",
                "confirmation_training/binding",
                "donor_65/run",
                "remote_cues/__main__",
                "donor_65/score",
                "distant_sums/custody",
                "short_reader_262/__init__",
                "short_reader_262/index",
                "short_reader_262/neural",
                "matched_remote/observation",
                "suffix_cache/index",
                "suffix_cache/engine",
                "suffix_cache/oracle",
                "boundary_snapshot/__init__",
                "within_width/analysis",
                "window_gain/__init__",
            )
        )
    )
    files = {p.name: file_hash(p) for p in (ROOT / "distant_sums").glob("*.py")}
    return code, source, digest(dict(model=MODEL, torch=torch, files=files))


def published():
    """Require both four-reader window reports and every F2 training decision."""
    # Load the standalone stdlib verifier. The window_gain package itself uses NumPy.
    public = run_path(str(ROOT / "window_gain/panel_table.py"))
    require(
        set(STAGES) <= public["PINS"].keys(), "pending four-reader development evidence"
    )
    public["report"]()
    records = boundaries()
    cards = {}
    chain = [FIRST, BASE["F2"]]
    for step in (10882, 11394, *STAGES):
        card = read(ROOT / f"gate_margins/evidence/F2-{step}.json")
        exact(card, dict(arm="F2", step=step, passed=True))
        link(card, cards, records)
        cards["F2", step] = card
        chain.append(card["chain"])
    require(len(set(chain)) == 6, "duplicate decision")
    stages = {}
    for step, width in STAGES.items():
        window = read(
            ROOT / f"window_gain/evidence/windows-{step}.json", public["PINS"][step]
        )
        record = records["F2", step]
        exact(
            window,
            dict(
                version="cycle-four-window-gain-v1",
                ticket=TICKET,
                cap=width,
                step=step,
                positions=record["positions"],
                split="development",
                seed=42,
            ),
        )
        keys(window["readers"], ("F1", "F2", "H1", "H2"))
        reader = window["readers"]["F2"]
        exact(reader, dict(checkpoint=record["checkpoint"], reported_gate=True))
        require(
            reader["blocked"] is None or reader["blocked"] is False, "blocked reader"
        )
        panel = window["results"]["constructed"]
        exact(panel, dict(cap=width, documents=40, suffix=256))
        require(
            all(map(pin, (reader["evidence"], panel["cases"], panel["targets"]))),
            "missing panel commitment",
        )
        if step == 11650:
            targets = panel["targets"]
        require(targets == panel["targets"], "unmatched suffix panel")
        path = ROOT / f"boundary_snapshot/evidence/F2-{step}.json"
        witness = file_hash(path)
        require(digest(read(path, witness)) == digest(record), "boundary changed")
        stages[str(step)] = dict(
            boundary=witness, evidence=reader["evidence"], cases=panel["cases"]
        )
    return (
        dict(profile=TICKET, stages=stages, chains=chain),
        record["checkpoint"],
        panel["metrics"]["nll"],
    )


def check_scores(results, previous, gpu):
    """Translate only the distance flag. Both views retain the short study's paired design."""
    flags = results["criteria"]
    keys(flags, ("positive_lower_band", "all_five", "useful_beyond_262k"))
    translated = flags.copy()
    translated["useful_beyond_131k"] = translated.pop("useful_beyond_262k")
    verify_results(dict(results, criteria=translated))
    prior = previous["results"]
    exact(prior, dict(parents=40, pairs=20, targets=10240, seed=42, draws=10000))
    require(
        digest(prior["cluster_counts"]) == digest(dict(en=10, zh=10)), "different pairs"
    )
    for slot in SLOTS:
        # The prior's short path is 262K. Only its intact full path was reused.
        earlier = prior["effects"][slot]["live_full"]
        actual = results["outcomes"][slot]["paths"]["long.native"]
        ref = [
            earlier["mean"],
            *earlier["ci95"],
            *(earlier["by_domain"][d] for d in ("en", "zh")),
        ]
        got = [
            actual["mean"],
            *actual["ci95"],
            *(actual["by_domain"][d] for d in GROUPS),
        ]
        require(
            all(type(b) is float and near(a, b) for a, b in zip(got, ref, strict=True)),
            "intact CPU path differs from paired replay",
        )
    for name, field in (("short", "F2_4k"), ("long", "F2_full")):
        require(
            near(results["native"][name]["gpu"], gpu[field]["mean"]),
            "GPU anchor mismatch",
        )
    anchors = previous["anchor_comparison"]
    for key, old in (
        ("gpu", "reported_gpu_nll"),
        ("mean_cpu_minus_gpu", "cpu_minus_gpu"),
        ("max_abs", "max_abs_per_history"),
    ):
        require(
            near(results["native"]["long"][key], anchors[old]),
            "full CPU/GPU discrepancy",
        )


def verify(path, expected, source):
    require(
        pin(expected) and pin(source) and expected != source,
        "two independent SHA-256 pins required",
    )
    data = read(Path(path), expected)
    prior = read(ROOT / "remote_endpoint/evidence/step-11778.json", source)
    # Also reject nonfinite fields outside the rows displayed below.
    digest([data, prior])
    keys(prior, ("binding", "receipt", "results", "anchor_comparison", "ordered"))
    for name in ("torch", "numpy"):
        require(
            type(data[name]) is str
            and re.fullmatch(r"[0-9]+\.[0-9]+[a-zA-Z0-9_.+-]{0,64}", data[name]),
            "invalid runtime version",
        )
    code, implementation, reader = implementations(data["torch"])
    approval, checkpoint, gpu = published()
    chain = approval["chains"][-1]
    receipt = prior["receipt"]
    both = [approval["stages"][str(step)]["boundary"] for step in STAGES]
    header = dict(
        **IDENTITY,
        version="paired-final-development-v1",
        design=PARENT,
        implementation=implementation,
        reader=reader,
        numpy=data["numpy"],
        torch=data["torch"],
        schedule=SCHEDULE,
        approval=approval,
        checkpoint=checkpoint,
    )
    require(
        digest(prior["binding"]) == digest(header), "changed source identity or stage"
    )
    fields = dict(
        **IDENTITY,
        version="short-endpoint-v1",
        design=DESIGN,
        code=code,
        select=False,
        checkpoint=checkpoint,
        chain=chain,
        evidence=source,
        receipt=receipt,
        source=digest(header),
        reader=reader,
        pairs=20,
        local_mutations=4,
        targets=10240,
    )
    keys(
        data,
        {
            *fields,
            "boundaries",
            "geometry",
            "docs",
            "anchors",
            "torch",
            "numpy",
            "archive",
            "results",
        },
    )
    exact(data, fields)
    require(
        digest(data["geometry"]) == digest(GEOMETRY) and data["boundaries"] == both,
        "different scope or boundary",
    )
    pins = [
        expected,
        source,
        *both,
        checkpoint,
        *approval["chains"],
        receipt,
        prior["ordered"],
        *(data[k] for k in ("archive", "anchors", "docs", "reader", "code", "source")),
    ]
    require(
        all(map(pin, pins)) and len(set(pins)) == len(pins),
        "missing or repeated commitments",
    )
    check_scores(data["results"], prior, gpu)
    return data


def render(path, expected, source):
    r = verify(path, expected, source)["results"]
    rules, parts = r["criteria"], r["outcomes"]
    candidate = parts["all"]["paths"]["short.full"]["mean"]
    joint = "cleared" if rules["all_five"] else "did not clear"
    remote = "cleared" if rules["useful_beyond_262k"] else "did not clear"
    lines = [
        "# A 4K neural reader with a 524K continuation index",
        "",
        f"At step 11,778, F2 with a 4K neural window and a full continuation index scored "
        f"**{candidate:.6f} nats per target**. It {joint} the joint test against all five controls. "
        f"The two comparisons for useful sparse information beyond 262K {remote} their joint threshold.",
        "",
        "All paths use the same trained weights, two queries and learned copy head. The 4K and "
        "524K neural windows contain 3,840 and 524,032 prompt tokens plus the same 256 targets. "
        "The added index predicts continuations from previously observed tokens. Its local, buffered "
        "and full views span 4,096, 266,240 and 524,288 positions including targets.",
        "",
        "## Paired differences",
        "",
        "Positive gains mean lower loss for the 4K neural reader with the full index. Each gain "
        "subtracts its loss from the control loss. The buffer drops the first 258,048 positions. "
        "The exchange substitutes the partner’s opening for those positions and keeps neural "
        "scores fixed. Both preserve the last 262,144 positions and a 4,096-token guard.",
        "",
        "Each of 10 English and 10 Chinese reciprocal pairs has equal weight. The 10,000 paired "
        "bootstrap draws resample whole pairs within language using PCG64 with seed 42. Each "
        "simultaneous band uses the 95th percentile of the largest absolute centered error across "
        "five controls. Only strictly positive lower limits on all targets count toward the two "
        "decisions. Block starts and later positions provide separate diagnostics.",
        "",
        "The final columns remove up to three pairs with the largest positive gains and report "
        "the remaining mean. This sensitivity check leaves the decisions unchanged.",
    ]
    for slot in SLOTS:
        lines.extend(
            [
                "",
                f"### {LABELS[slot]}",
                "",
                "| Control | Gain | Paired 95% CI | Simultaneous 95% band | English | Chinese "
                "| Pairs + / − / = | Median | Removed | Remaining mean |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for key in CONTROLS:
            v = parts[slot]["contrasts"][key]
            lines.append(
                row(
                    LABEL[key],
                    fmt(v["mean"]),
                    interval(v["ci95"]),
                    interval(v["band95"]),
                    *(fmt(v["by_domain"][d]) for d in GROUPS),
                    " / ".join(str(v[k]) for k in ("positive", "negative", "tied")),
                    fmt(v["median"]),
                    v["removed"],
                    fmt(v["without_largest"]),
                )
            )
    lines.extend(
        [
            "",
            "## Loss by neural window and index",
            "",
            "Native uses the learned pointer alone for copying. Each block has one first slot and 31 later slots.",
            "",
            "| Neural | Index | Mean NLL | Paired 95% CI | English | Chinese | First | Later |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    widths = {"short": "4K", "long": "524K"}
    for name in PATHS:
        base, scope = name.split(".")
        v = parts["all"]["paths"][name]
        lines.append(
            row(
                widths[base],
                scope,
                f"{v['mean']:.6f}",
                "[%.6f, %.6f]" % tuple(v["ci95"]),
                *(f"{v['by_domain'][d]:.6f}" for d in GROUPS),
                *(f"{parts[s]['paths'][name]['mean']:.6f}" for s in ("first", "later")),
            )
        )
    lines.extend(
        [
            "",
            "## Sparse successor choices",
            "",
            "Counts refer to target sites. The first three comparisons count changes to the normalized "
            "successor distribution relative to the full index. A remote winner comes from the exchanged "
            "region in the intact history, at least 265,985 positions before the target. The final column "
            "counts sites where at least one such winner matches the observed target.",
            "",
            "| Language | Targets | Local | Buffer | Exchange | Remote winner | Correct remote winner |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for lang in ("all", *GROUPS):
        lines.append(
            row(
                lang.title(),
                10240 if lang == "all" else 5120,
                *(
                    r["counts"][lang][k]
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
    lines.extend(
        [
            "",
            "## Native prediction checks",
            "",
            "All contrasts use CPU BF16 predictions. The GPU development logs check numerical agreement "
            "on 40 packed histories. Absolute discrepancies use the native loss per history.",
            "",
            "| Neural | CPU | GPU | CPU minus GPU | Mean absolute | Maximum absolute |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for base in BASES:
        x = r["native"][base]
        lines.append(
            row(
                widths[base],
                f"{x['cpu']:.7f}",
                f"{x['gpu']:.7f}",
                fmt(x["mean_cpu_minus_gpu"]),
                f"{x['mean_abs']:.6g}",
                f"{x['max_abs']:.6g}",
            )
        )
    lines.extend(
        [
            "",
            "## Scope and verification",
            "",
            "These results concern one seed and repeatedly examined packed development histories. "
            "Repetitions across sources may explain sparse matches. The comparison cannot establish "
            "long-document reasoning, distant information retained by neural state, generalization or "
            "eligibility to scale. The 136.47× ratio compares prompt lengths only. The index still reads "
            "the full history. Latency and peak memory remain unmeasured.",
            "",
            "The [protocol](DESIGN.md) reuses the intact scores from the [matched replay]"
            "(../remote_endpoint/evidence/step-11778.json). Step 11,650 binds the shorter crop only. "
            "The [final decision](../gate_margins/evidence/F2-11778.json) and [four-reader evidence]"
            "(../window_gain/evidence/windows-11778.json) identify the training endpoint. The public audit "
            "checks commitments and aggregate identities. Verifying individual histories, lookup order, "
            "mutations and resampled intervals requires the private archives.",
            "",
            f"Aggregate SHA-256 `{expected}`",
            "",
            f"Matched replay SHA-256 `{source}`",
        ]
    )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("path", type=Path)
    cli.add_argument("--sha256", required=True)
    cli.add_argument(
        "--source", required=True, help="SHA-256 of the matched endpoint aggregate"
    )
    args = cli.parse_args()
    try:
        print(render(args.path, args.sha256, args.source), end="")
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        AttributeError,
        OverflowError,
    ) as exc:
        cli.error(str(exc))
