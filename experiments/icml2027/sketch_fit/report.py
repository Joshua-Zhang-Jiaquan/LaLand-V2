"""Readable per-stage account of the frozen head fits and training validation."""

from . import ARMS, FITS, PIN, load


def render(v):
    val = v["validation"]
    rows = val["readers"]
    n = val["targets"]
    checks = val["controls"]
    out = [
        "# Six fixed fits on the F2 training histories", "",
        "[Study](../sketch_trial/DESIGN.md) · [Fitting code](../sketch_trial/training.py) · "
        "[Receipt format](../sketch_shards/README.md) · [Frozen report](frozen.json)", "",
        "The backbone is frozen F2 at step 11,778. Every history has 16,384 tokens. "
        "Only the first 16,128 positions of the 192 fitting histories supplied the "
        "projection and word counts. This gives 3,096,576 prompt tokens and 49,152 "
        "supervised next-token targets for each full fit. The last 48 histories supply "
        "12,288 training-validation targets. There was no selection among the readers.", "",
        "## Training validation", "",
        "Each row reports loss per target in nats. Fixed and broken count changes to "
        "greedy correctness against the same native F2 prediction. The native row "
        "includes the original learned pointer.", "",
        "| Reader | Loss | Greedy hits | Accuracy | Fixed | Broken | Loss saved vs native |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    names = dict(native="Native", L="L · Lexical", S="S · Single search",
                 F="F · Same query", R="R · Revised query")
    for k, name in names.items():
        r = rows[k]
        out.append(f'| {name} | {r["nll"]:.7f} | {r["hits"]:,} | {r["accuracy"]:.3%} | '
                   f'{r["wins"]:,} | {r["regressions"]:,} | '
                   f'{rows["native"]["nll"]-r["nll"]:+.7f} |')
    out += ["", "F and R both execute S and have the same upper limit of 96 postings. "
            "The second search in R revises the query using S. "
            f'The revised key differed on {checks["changed_addresses"]:,} of {n:,} predictions. '
            f'The training-validation loss difference F minus R was '
            f'{rows["F"]["nll"]-rows["R"]["nll"]:+.7f}. The registered decision uses a '
            "separate development comparison. These training figures carry no inference "
            "about unseen histories.", "",
            "## Fitting", "",
            "All six zero-initialized 40-parameter fits used the same L2 penalty of 0.0001. "
            "S_even generated the feedback inputs of odd fitting documents and S_odd those "
            "of even documents. S trained on all 192 generates the feedback at validation. "
            "The candidate counts include the native offers and deduplicate repeated IDs.", "",
            "| Fit | Histories | Candidate entries | Iterations | Evaluations | Loss | "
            "Penalized loss | Max abs. gradient | Adjusted | Max repair |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key in FITS:
        f = v["details"][key]
        out.append(f'| {key} | {f["rows"]} | {f["candidates"]:,} | {f["iterations"]} | '
                   f'{f["evaluations"]} | {f["loss"]:.8f} | {f["penalized"]:.8f} | '
                   f'{f["infinity_norm"]:.4g} | {f["adjusted"]} | {f["maximum_adjustment"]:.4g} |')
    out += ["", f'The two fold models changed the key for {v["batches"]["FR"]["changes"]:,} '
            "of 49,152 fitting positions. A changed key alone need not alter the candidate "
            "set or its best token.", "",
            "## Validation work and zero correction", "",
            "Counts cover all 48 validation documents. The index holds 7,424,072 bytes per "
            "request. This excludes neural computation and other buffers. The zero "
            "correction uses the recorded native scores to identify ranking changes from "
            "ties and score rounding.", "",
            "| Reader | Postings | Unique positions | Distinct words | Candidates | "
            "Max per target | Repairs | Max repair | Clipped | Zero ties | Rounded | "
            "Zero clipped | Max zero loss error |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k in ARMS:
        c = checks["controls"][k]
        out.append(f'| {k} | {c["postings"]:,} | {c["unique"]:,} | {c["distinct"]:,} | '
                   f'{c["candidates"]:,} | {c["maximum_candidates"]} | {c["probability_repairs"]:,} | '
                   f'{c["maximum_repair"]:.4g} | {c["clipped"]:,} | {c["native_ties"]:,} | '
                   f'{c["rounding_changes"]:,} | {c["zero_clipped"]:,} | {c["maximum_loss_error"]:.4g} |')
    out += ["", "## Recheck the release", "",
            f'The training freeze has SHA-256 `{PIN}`. The receipt contains summary statistics '
            "and digest commitments only. Per-document traces, titles, coefficient vectors "
            "and labels stay in the private training store. Run the following checks from "
            "`experiments/icml2027`.", "",
            "~~~sh", "python -BS -m sketch_fit.report | cmp - sketch_fit/README.md",
            "python -BS -m unittest discover -s sketch_fit/tests -v", "~~~"]
    return "\n".join(out)+"\n"


if __name__ == "__main__":
    print(render(load()), end="")
