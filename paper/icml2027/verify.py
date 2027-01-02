"""Check the anonymous draft against published development aggregates only."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
PILOTS = ("A-128", "B-128", "B-4736")
TINY = {
    "gain": "Gain labels",
    "evidence": "Evidence labels",
    "loop": "Evidence and two tied updates",
    "copy": "Copy head",
    "copy-loop": "Copy head and tied updates",
}


def check(ok, label):
    if not ok:
        raise ValueError(label)


def expand(main, root=ROOT):
    """Follow the actual draft input chain. Every reviewed insert must appear once."""
    expected = {"appendix"} | {"results/" + p.stem for p in (root / "results").glob("*.tex")}
    seen = set()

    def include(m):
        name = m.group(1)
        check(name in expected - seen, "Unknown or repeated TeX input " + name)
        seen.add(name)
        return re.sub(r"\\input\{([^}]+)\}", include, (root / (name + ".tex")).read_text())

    text = re.sub(r"\\input\{([^}]+)\}", include, main)
    check(expected == seen, "Missing TeX input")
    return text


def inventory(text):
    """Count typeset data rows after header rules, including tables with two panels."""
    bodies = re.findall(r"\\begin\{table\*?\}(.*?)\\end\{table\*?\}", text, re.S)
    counts = {}
    for body in bodies:
        labels = re.findall(r"\\label\{(tab:[^}]+)\}", body)
        check(len(labels) == 1 and labels[0] not in counts, "Unlabelled or duplicate table")
        parts = body.split(r"\midrule")
        check(len(parts) > 1 and body.count(r"\bottomrule") == 1, "Unrecognized data table")
        counts[labels[0]] = "".join(parts[1:]).split(r"\bottomrule")[0].count("\\\\")
        check(counts[labels[0]] > 0, "Missing data rows")
    return len(counts), sum(counts.values())


def load_records(source):
    expected = {"score-pilot", "paired-pilot", "attention-b4736"}
    expected.update("diag-" + k.lower().replace("-", "") for k in PILOTS)
    expected.update("tiny-" + k for k in TINY)
    data = {}
    for line in (ROOT / "results/sources.sha256").read_text().splitlines():
        sha, name = line.split()
        key = Path(name).stem
        check(key in expected and name == key + ".json" and key not in data, name)
        blob = (source / name).read_bytes()
        check(hashlib.sha256(blob).hexdigest() == sha, f"Changed aggregate {name}")
        data[key] = json.loads(blob)
    check(set(data) == expected, "Missing aggregate")
    probe = ROOT.parents[1] / "experiments/icml2027/architecture/evidence/distinct_probe.json"
    raw = probe.read_bytes()
    check(hashlib.sha256(raw).hexdigest()
          == "33719d4f27c8f0bf1ea80e48333657de1c4fb08cb5ab83b5be8c2ffdf77495e0",
          "Modified distinct-token result")
    data["distinct"] = json.loads(raw)
    return data


def count(rate, n):
    raw = rate * n
    check(0 <= raw <= n and math.isclose(raw, round(raw)), "Fractional count")
    return str(round(raw))


def interval(ci):
    return "[" + ",".join(f"{n:+.5f}" for n in ci) + "]"


def add_row(rows, label, *cells):
    check(label not in rows, "Duplicate table label")
    rows[label] = list(cells)


def expected_rows(data):
    rows = {k: {} for k in ("causal", "route", "ablation", "linked", "tiny")}
    scores = data["score-pilot"]
    paired = data["paired-pilot"]
    check(paired["split"] == "development" and paired["documents"] == 40, "Binding split")
    check(len(scores["measurements"]) == len(scores["context_short_minus_long"]) == 3,
          "Unexpected pilot count")
    for i, name in enumerate(PILOTS):
        row = scores["measurements"][i]
        ck = row["checkpoint"]
        key = "diag-" + name.lower().replace("-", "")
        raw = data[key]
        diag = raw["measurements"]
        check(row["split"] == diag["split"] == "development", name)
        check(f"{ck['arm']}-{ck['step']}" == name and ck["seed"] == 42, name)
        check(ck["positions"] == (67_108_864 if i < 2 else 2_483_027_968), name)
        check(ck["sha256"] == raw["receipt"]["checkpoint"] ==
              paired["measurements"][key]["checkpoint"], "Mismatched checkpoints")
        lang, linked = row["language"], row["linked"]
        check(lang["panel"] == linked["panel"] == diag["panel"], "Panel identity")
        check(lang["tokenizer"] == linked["tokenizer"] == diag["tokenizer"], "Tokenizer")
        c = scores["context_short_minus_long"][i]
        loss = [lang["metrics"][side]["nll"] for side in ("short", "long")]
        check(math.isclose(loss[0] - loss[1], c["estimate"]), "Direction of contrast")
        add_row(rows["causal"], name, *(f"{x:.4f}" for x in loss), interval(c["ci95"]))
        r = diag["overall"]["intact"]
        check(diag["trials"] == 80 and diag["documents"] == 40, "Probe count")
        diff = diag["paired"]["wrong_minus_oracle_nll"]["estimate"]
        check(math.isclose(diff, r["wrong"]["nll"] - r["oracle"]["nll"]), "Intervention")
        add_row(rows["route"], name,
                *(count(r[k], 80) for k in ("region_hit", "candidate_hit", "hit")),
                f"{r['learned']['nll']:.4f}", f"{diff:+.5f}")
        z = linked["overall"]
        check(z["queries"] == 512 and z["tokens"] == 1999 and z["required_pages"] == 768,
              "Linked denominator")
        check(z["complete_hits"] == 0 and z["exact_given_all"] is None, "No complete hit")
        for arm in ("learned", "oracle"):
            check(r[arm]["exact"] == z[arm]["exact"] == 0, "Revisit zero-count claims")
        add_row(rows["linked"], name,
                *(f"{z[k]['causal_nll']:.4f}" for k in ("learned", "oracle", "wrong")),
                count(z["page_recall"], 768))
    late = data["diag-b4736"]["measurements"]
    check(data["attention-b4736"]["checkpoint"] == data["diag-b4736"]["receipt"]["checkpoint"],
          "CPU checkpoint")
    for key, name in (("linear_only", "Linear only"), ("sparse_only", "Sparse only"),
                      ("recent1", "One recent page"), ("recent3", "Three recent pages"),
                      ("shuffle", "Shuffled read")):
        e = late["paired"]["learned_minus_" + key + "_nll"]
        intact = late["overall"]["intact"]
        check(math.isclose(e["estimate"], intact["learned"]["nll"] - intact[key]["nll"]), name)
        add_row(rows["ablation"], name, f"{e['estimate']:+.5f}", interval(e["ci95"]))
    for key, label in TINY.items():
        toy = data["tiny-" + key]
        m = toy["measurements"][-1]
        check(toy["split"] == "synthetic" and m["step"] == 400 and toy["examples"] == 128,
              "Synthetic endpoint")
        add_row(rows["tiny"], label, *(count(m[k], 128) for k in ("hit", "exact", "oracle_exact")))
    distinct = data["distinct"]
    probe = distinct["records"][-1]
    check(probe["step"] == 400 and distinct["rows"] == 128 and distinct["parameters"] == 52961,
          "Different synthetic budget")
    rows["order"] = {}
    for key, name in (
        ("live", "Live"), ("correct_first", "Forced first"), ("correct_second", "Forced second"),
        ("head_off", "Live, copy disabled"), ("correct_head_off", "Forced first, copy disabled"),
        ("wrong", "Wrong pages"), ("correct_shuffled", "Shuffled values"),
    ):
        add_row(rows["order"], name, count(probe["reads"][key]["exact"], 128))
    return rows


def verify_concentration(main, appendix):
    """Lock the illustrative geometry and claim scope. This does not prove the inequality."""
    prefix = (524_288 - 32) // 16
    background = prefix - 3
    numerator = 2 * (2 * 64) * (10 - 1)
    number = lambda n: f"{n:,}".replace(",", "{,}")
    check(main.count(r"\ref{app:concentration}") == 1 and
          appendix.count(r"\label{app:concentration}") == 1, "Missing concentration result")
    section = " ".join(appendix.split(r"\label{app:concentration}")[1].split(
        r"\section{", 1)[0].split())
    check(all(t in section for t in (
        f"524,288 positions has {prefix:,} complete",
        r"\(N=" + number(background) + r"\)",
        r"\(H=2\)", r"\(D=128\)", r"\(k=0\)", r"\(\tau=0.1\)",
        r"at most \(" + number(numerator) + r"\) pages can qualify",
        r"\lceil1/\tau\rceil-1", "If all entries are positive", "exact arithmetic",
        "unrestricted logits", "neither limits exact retrieval nor rules out useful",
    )), "Changed concentration bound or assumptions")


def verify_endpoint_language(main, data, indexed):
    """Cross-check the final comparison separately from the early loop pilot."""
    import endpoint_records as ep
    raw = " ".join(main.split(r"\begin{abstract}")[1].split(r"\end{abstract}")[0].split())
    step, _, documents = data
    windows, cost = (documents[k] for k in ep.files(step)[:2])
    keyed = windows["results"]["injected"]["arms"]
    gain = windows["results"]["constructed"]["metrics"]["nll"]
    estimates = [cost["results"][k]["credited_hours"]["effects"]["interpolated"]["relative"]
                 for k in ("F", "H")]
    lo, hi = estimates[0]["ci95"]
    paired = cost["results"]["F"]["credited_hours"]["effects"]["interpolated"]
    contrast = paired["context"]
    left, right = contrast["ci95"]
    body = " ".join(main.split())
    check(abs(paired["long"]["mean"] - paired["short"]["mean"] - contrast["mean"]) < 1.e-12
          and left < 0 < right and
          (f"F2's loss reduction over F1 at 16K exceeded its 4K reduction by "
           f"\\({contrast['mean']:.6f}\\) nats per target "
           f"\\([{left:.6f},{right:+.6f}]\\)") in body,
          "Incorrect estimate of differential benefit at 16K")
    check(cost["positions"] == 10**10 and step == 11778 and cost["trained_width"] == 524288,
          "Unexpected exposure for the final abstract")
    check("four 200M readers for 10B positions each" in raw
          and 0 < lo < estimates[0]["mean"] < hi and estimates[1]["ci95"][1] < 0
          and ("At equal estimated optimizer cost, training with a second query reduced ordinary 16K loss "
               f"in the flat reader by {100 * estimates[0]['mean']:.3f}\\% "
               f"(95\\% interval {100*lo:.3f}--{100*hi:.3f}\\%) and hurt the hierarchical reader.") in raw,
          "Recheck the matched budget and interaction in the abstract")
    check(all(v["all"]["min_gap"] > 262144 and v["all"]["exact"] == v["all"]["n"] == 40
              for v in keyed.values()) and len(keyed) == 4
          and all(gain[k+"_gain"]["ci95"][0] < 0 < gain[k+"_gain"]["ci95"][1] for k in keyed)
          and "All four retrieved every planted fact beyond 262K." in raw
          and "None showed a clear reduction in packed-text loss from extending 4K to 524K." in raw,
          "Recheck the scope of the 524K result")
    comparisons = indexed["results"]["outcomes"]["all"]["contrasts"]
    check(comparisons["native_long"]["positive"] == indexed["pairs"] == 20
          and comparisons["local"]["positive"] == 4
          and "beat the native long reader in 20 of 20 pairs, but beat a local index in only four." in raw,
          "Changed scope of the index comparison")


def verify_external_language(main):
    """Link the same 64 development histories across four distinct comparisons."""
    import blend_records as blend
    import history_records as histories
    import query_intervention_records as item
    b = blend.load()
    source = b[blend.CONTEXT]
    h = histories.load()["history_profile/result.json"]
    q = item.load()[item.PRIMARY]
    check(h["receipt_hashes"]["F2-16"] == q["receipt_hashes"]["F2-16"]
          == source["score_receipts"]
          and h["archive"] == q["archive"] == source["archive"]
          and h["linked_targets"] == q["linked_targets"] == source["target_hash"]
          and h["panel_digest"] == q["panel_digest"]
          and q["model_step"] == h["model_step"] == source["step"] == 11778,
          "Different external reader evidence")
    trial = q["intervention"]["effects"][8]
    width = h["histories"]["effects"][11]
    hand = source["results"]["nll"]
    selected = b[blend.PRIMARY]["means"][blend.PICK]
    counts = b[blend.GREEDY]["records"]
    delta = counts[blend.ARM]["right"] - counts["contextual"]["right"]
    contextual = hand["contextual"]
    check((width["model"], width["left"], width["right"]) == ("F2", "R4", "R16")
          and width["simultaneous"][0] > 0 and (trial["width"], trial["contrast"]) == (16, "contextual")
          and -.001 < trial["simultaneous"][0] < 0 < trial["simultaneous"][1] < .001
          and b[blend.PRIMARY]["histories"] == 64 and b[blend.PRIMARY]["targets"] == 16384
          and abs(b[blend.PRIMARY]["means"]["contextual"] - contextual) < 1.e-12,
          "Revisit the query and external reader interpretation")
    plain = " ".join(main.split())
    abstract = plain.split(r"\begin{abstract}")[1].split(r"\end{abstract}")[0]
    check("On 64 reused 16K histories, turning off that query at inference "
          "left contextual loss nearly unchanged." in abstract and
          (f"reduced loss from {contextual:.3f} to {selected:.3f} nats.") in abstract and
          (f"from {hand['calibrated']:.3f} with calibrated copy to {contextual:.3f} nats.") in plain and
          (f"from 4K saved {width['mean']:.3f} nats") in plain and
          "changed loss by less than 0.001 nats in either direction within the joint interval" in plain and
          (f"at weight 0.25 reduced loss to {selected:.3f} and added {delta} correct next tokens") in plain,
          "External reader text differs from the scored panel")


def verify_followups(main):
    """Pin each headline to its own reader, timing boundary and comparison panel."""
    import addresses_records as a
    import streaming_records as s
    import passage_records as p
    import retrieval_records as r
    gap = a.load()[a.DOT]["comparison"]["effects"][2]
    median = s.load()[s.TIME]["clocks"]["clocks"]["cpu"]["score"]["ratios"]["I1/E"]["median"]
    panels = p.load()
    ordinary, packed = (panels[f"{p.READ}/{k}.json"] for k in ("ordinary", "packed"))
    gain, loss = (v["comparison"]["effects"]["safe"]["mean"] for v in (ordinary, packed))
    guard = r.load()["passage_trust/packed.json"]
    n = guard["source"]["pairs"]
    lost = guard["comparison"]["effects"]["safe"]["worse"]
    plain = " ".join(main.split())
    check((gap["left"], gap["right"]) == ("C2", "Q") and gap["mean"] > 0 and
          f"40-byte key per older event raised loss by {gap['mean']:.4f} nats over exact scores" in plain
          and 0 < median < 1 and
          f"updating an inverse saved a median {100 * (1 - median):.1f}\\% of CPU time, "
          "excluding neural inference and search" in plain and gain > 0 > loss and
          f"saved {gain:.4f} nats at 16K and cost {-loss:.4f} at 524K." in plain and
          f"the unchanged reader still won on {lost} of {n} packed pairs" in plain and
          "On separate paired histories" in plain, "Unexpected follow-up claims")


def verify(source):
    data = load_records(source)
    results = (ROOT / "results/phase_a.tex").read_text()
    tables = re.findall(r"\\begin\{table\}(.*?)\\end\{table\}", results, re.S)
    expected = expected_rows(data)
    check(len(tables) == len(expected), "Unexpected number of tables")
    n = 0
    for table in tables:
        key = re.search(r"\\label\{tab:(\w+)\}", table).group(1)
        rows = {}
        for line in table.split(r"\midrule", 1)[1].splitlines():
            if "&" not in line:
                continue
            fields = line.split(r"\\")[0].replace(r"\(", "").replace(r"\)", "").split("&")
            add_row(rows, fields[0].strip(), *("".join(c.split()) for c in fields[1:]))
        check(rows == expected.pop(key), f"Table {key} disagrees with the source records")
        n += len(rows)
    main = (ROOT / "main.tex").read_text()
    from screen_records import verify as verify_routing, PINNED
    routing = verify_routing(source.parent)
    check(r"\input{results/routing}" in main,"Missing routing insert")
    from state_records import verify as verify_state, verify_abstract, SOURCES, INITIAL, ARMS
    state = verify_state(source.parent)
    check(r"\input{results/state}" in main, "Missing iterative state comparison")
    appendix = (ROOT / "appendix.tex").read_text()
    check(r"\input{results/state_detail}" in appendix, "Missing state results appendix")
    verify_concentration(main, appendix)
    verify_abstract(main, source.parent)
    from decoder_records import verify as verify_decoder, SOURCES as EXTRA, CELLS, PREFIX
    decoder = verify_decoder(source.parent)
    check(r"\input{results/decoder}" in main and r"\input{results/decoder_detail}" in appendix,
          "Missing decoder and context results")
    from stack_records import verify as verify_stack, SOURCES as STACK_INPUTS, FLAT, MATCHES
    stack = verify_stack(source.parent)
    check(all(decoder.count("\\input{results/" + k + "}") == 1 for k in
              ("stack", "flat_rows", "stack_detail")) and r"\input{results/safety}" in appendix,
          "Missing eight-cell or safety results")
    abstract = " ".join(main.split(r"\begin{abstract}")[1].split(r"\end{abstract}")[0].split())
    check("training with two state updates instead of one" in abstract and
          "At fixed weights, omitting the second update at inference had no clear effect "
          "on text loss and changed no answer's correctness." in abstract and
          "These comparisons use one training seed and development data." in abstract,
          "Recheck the distinction between matched training and fixed-weight inference")
    from copy_records import verify as verify_copy, SOURCES as COPY_INPUTS
    copy_detail = verify_copy(source.parent)
    check(appendix.count(r"\input{results/copy_detail}") == 1, "Missing address comparison")
    from shared_records import verify as verify_shared, SOURCES as SHARED_INPUTS
    shared = verify_shared(source.parent)
    check(appendix.count(r"\input{results/shared_detail}") == 1, "Missing shared reader evidence")
    from operator_records import verify as verify_cpu, SOURCES as CPU_INPUTS
    cpu = verify_cpu()
    check(appendix.count(r"\input{results/operator_detail}") == 1, "Missing CPU evidence")
    from value_records import verify as verify_values, SOURCES as VALUE_INPUTS
    diagnostic = verify_values()
    check(appendix.count(r"\input{results/value_detail}") == 1, "Missing signed omission audit")
    from placement_records import verify as verify_placement, SOURCES as PLACEMENT_INPUTS
    verify_placement()
    check(appendix.count(r"\input{results/placement}") == 1, "Missing placement check")
    from frequency_records import verify as verify_frequency, SOURCES as FREQUENCY_INPUTS
    from lookup_records import verify as verify_lookup, SOURCES as LOOKUP_INPUTS
    verify_frequency()
    verify_lookup()
    check(appendix.count(r"\input{results/frequency}") == 1, "Missing frequency comparison")
    check(appendix.count(r"\input{results/lookup}") == 1, "Missing lookup replay")
    from precision_records import verify as verify_precision, SOURCES as PRECISION_INPUTS
    verify_precision()
    check(appendix.count(r"\input{results/precision}") == 1, "Missing precision comparison")
    from language_records import verify as verify_language, SOURCES as LANGUAGE_INPUTS
    verify_language()
    check(appendix.count(r"\input{results/language}") == 1, "Missing ordinary language study")
    from joint_records import verify as verify_joint, SOURCES as JOINT_INPUTS
    verify_joint()
    check(appendix.count(r"\input{results/joint}") == appendix.count(r"\input{results/phrase}") == 1,
          "Missing switch or posting intervention")
    from read_records import verify as verify_reads, NEW as READ_INPUTS
    verify_reads()
    for artifact in ("sharing", "readspan", "decline"):
        check(appendix.count(r"\input{results/" + artifact + "}") == 1, "Missing read comparison")
    from loop_records import verify as verify_loop, SOURCES as LOOP_INPUTS
    verify_loop()
    check(appendix.count(r"\input{results/loop_effect}") == 1, "Missing fixed state intervention")
    from gate_records import verify as verify_gates, NEW as GATE_INPUTS
    from window_records import verify as verify_window, SOURCES as WINDOW_INPUTS
    from correction_records import verify as verify_correction, NEW as CORRECTION_INPUTS
    from coverage_records import verify as verify_coverage, SOURCES as COVERAGE_INPUTS
    from cycle_four_records import verify as verify_four, SOURCES as FOUR_INPUTS
    from reach_records import verify as verify_reach, SOURCES as REACH_INPUTS
    from long_records import verify as verify_long, SOURCES as LONG_INPUTS
    from index_records import verify as verify_index, SOURCES as INDEX_INPUTS
    from serving_records import verify as verify_serving, SOURCES as SERVING_STUDIES
    from fixed_records import verify as verify_fixed, SOURCES as FIXED_INPUTS, BOUNDARIES
    from compact_records import verify as verify_compact, SOURCES as COMPACT_INPUTS
    from distant_records import (
        verify as verify_distant, SOURCES as DISTANT_INPUTS, BOUNDARIES as DISTANT_BOUNDARIES,
    )
    import endpoint_records as endpoint
    import exposure_records as exposure
    exposure.verify()
    import arithmetic_records as arithmetic
    arithmetic.verify()
    check(set(arithmetic.BOUNDARIES) <= set(DISTANT_BOUNDARIES),
          "Changed arithmetic checkpoint inventory")
    import continuation_records as continuation
    continuation.verify()
    verify_compact()
    verify_distant()
    verify_fixed()
    verify_long()
    verify_index()
    verify_serving()
    verify_four()
    verify_reach()
    previous = set().union(
        FOUR_INPUTS, COVERAGE_INPUTS, CORRECTION_INPUTS, GATE_INPUTS, WINDOW_INPUTS,
        READ_INPUTS, LOOP_INPUTS, JOINT_INPUTS, LANGUAGE_INPUTS, PRECISION_INPUTS,
        CPU_INPUTS, VALUE_INPUTS, PLACEMENT_INPUTS, FREQUENCY_INPUTS, LOOKUP_INPUTS,
        PINNED, STACK_INPUTS, COPY_INPUTS, SHARED_INPUTS,
        {"screens/" + k for k in SOURCES | EXTRA if k != INITIAL},
    )
    additions = (
        (REACH_INPUTS, 8), (LONG_INPUTS, 9), (INDEX_INPUTS, 5),
        ({d + "/trained-11394.json" for d in SERVING_STUDIES}, 4),
        (COMPACT_INPUTS, 3), (DISTANT_INPUTS, 4), (continuation.SOURCES, 4),
        (exposure.SOURCES, 3), (arithmetic.SOURCES, 5),
    )
    for group, size in additions:
        check(len(group) == size and previous.isdisjoint(group), "Duplicate or missing input")
        previous.update(group)
    fixed = set(FIXED_INPUTS) | set(BOUNDARIES)
    check(len(fixed) == 19 and (fixed & previous) == {
        "window_gain/evidence/windows-10882.json", "window_gain/evidence/windows-11394.json",
    }, "Unexpected shared references in fixed-window analysis")
    previous.update(fixed)
    check(len(DISTANT_BOUNDARIES) == 4 and (set(DISTANT_BOUNDARIES) & previous) == {
        "boundary_snapshot/evidence/F1-11394.json", "boundary_snapshot/evidence/F2-11394.json",
    }, "Unexpected shared boundaries in two-source analysis")
    previous.update(DISTANT_BOUNDARIES)
    import four_way as paired
    through = paired.THROUGH
    binding = paired.records()
    text = endpoint.render(binding)
    check((ROOT / "results/four_way.tex").read_text() == paired.render(binding)
          and main.count(r"\input{results/four_way}") == 1, "Changed main length table")
    check((ROOT / "results/endpoint.tex").read_text() == text, "Changed endpoint table")
    inputs = endpoint.sources(through)
    overlap = set(endpoint.FIXTURE) | set(BOUNDARIES) | set(DISTANT_BOUNDARIES)
    check(inputs & previous == overlap, "Unexpected shared endpoint records")
    previous.update(inputs)
    check(not set(paired.HISTORICAL) & previous, "Duplicated literal audit source")
    previous.update(paired.HISTORICAL)
    import query_records as q
    q.verify()
    missing = {f"within_width/evidence/step-{s}.json" for s in q.PINS if s > 11394}
    check(q.SHARED - previous == missing and not q.SOURCES & previous,
          "Unexpected overlap with earlier query records")
    previous.update(q.SOURCES | missing)
    import read_control_records as controls
    controls.verify()
    check(set(controls.SHARED) <= previous and not set(controls.SOURCES) & previous
          and len(controls.SOURCES) == 3, "Unexpected read control inputs")
    previous.update(controls.SOURCES)
    import opening_records as op
    op.verify()
    check(not op.SOURCES & previous, "Unexpected duplicate opening measurements")
    previous.update(op.SOURCES)
    import index_final_records as index
    index.verify()
    verify_endpoint_language(main, binding, index.load()[index.SHORT])
    check(not set(index.SOURCES) & previous, "Duplicated continuation records")
    previous.update(index.SOURCES)
    import backoff_records as backoff
    backoff.verify()
    check(backoff.SHARED <= previous and previous.isdisjoint(backoff.SOURCES)
          and len(backoff.SOURCES) == 2, "Changed backoff inputs")
    previous.update(backoff.SOURCES)
    import ordinary_records as ordinary
    ordinary.verify()
    check(ordinary.SHARED <= previous and previous.isdisjoint(ordinary.SOURCES)
          and len(ordinary.SOURCES) == 4, "Changed ordinary backoff inputs")
    previous.update(ordinary.SOURCES)
    import calibration_records as calibration
    calibration.verify(main)
    check(calibration.SHARED <= previous and previous.isdisjoint(calibration.SOURCES)
          and len(calibration.SOURCES) == 7, "Changed calibration inputs")
    previous.update(calibration.SOURCES)
    import context_records as context
    import history_records as history
    import query_intervention_records as intervention
    import blend_records as blend
    import reader_endpoint_records as reader_endpoint
    import reranker_records as reranker
    import archive_records as compressed
    import service_cost_records as service_cost
    import ridge_records as ridge
    import streaming_records as streaming
    import addresses_records as addresses
    import passage_records as passage
    import retrieval_records as retrieval
    for section, count in ((context, 1), (history, 2), (intervention, 2), (blend, 7),
                           (reader_endpoint, 6), (reranker, 10), (compressed, 6),
                           (service_cost, 4), (ridge, 8), (streaming, 12),
                           (addresses, 12), (passage, 11), (retrieval, 5)):
        section.verify()
        check(section.SHARED <= previous and previous.isdisjoint(section.SOURCES)
              and len(section.SOURCES) == count, f"Changed external inputs in {section.__name__}")
        previous.update(section.SOURCES)
    verify_external_language(main)
    verify_followups(main)
    import memory_records as memory
    memory.verify()
    check(memory.SHARED <= previous and previous.isdisjoint(memory.SOURCES)
          and len(memory.SOURCES) == 4, "Changed final reader inputs")
    previous.update(memory.SOURCES)
    verify_coverage()
    verify_correction()
    verify_gates()
    verify_window()
    for artifact in (
        "gates", "window", "correction", "coverage", "cycle_four", "reach",
        "long_training", "exposure", "arithmetic", "endpoint", "query", "read_controls", "opening", "index_final", "backoff", "ordinary", "calibration",
        "context", "history", "query_intervention", "blend", "reader_endpoint", "reranker",
        "archive", "service_cost", "ridge", "streaming", "addresses", "passage", "retrieval",
        "memory", "fixed", "distant", "continuation", "guarded", "serving", "compact",
    ):
        check(appendix.count(r"\input{results/" + artifact + "}") == 1, "Missing control evidence")
    manuscript = expand(main)
    table_count, data_rows = inventory(manuscript)
    check(table_count == len(tables)+62 and
          data_rows == n+319+len(backoff.CONTROLS)+len(backoff.READERS)+len(ordinary.CONTRASTS)
          +len(memory.CONTROLS)+len(q.PINS)+len(ARMS)+len(CELLS)+len(PREFIX)+len(FLAT)+len(MATCHES),
          "Table inventory differs from verified row counts")
    bib = (ROOT / "references.bib").read_text()
    entries = re.findall(r"@\w+\{([\w-]+),", bib)
    cites = re.findall(r"\\cite[pt]?\{([^}]+)\}", manuscript)
    keys = {k.strip() for citation in cites for k in citation.split(",")}
    check(len(entries) == len(keys) and set(entries) == keys, "Bibliography")
    labels = re.findall(r"\\label\{([^}]+)\}", manuscript)
    refs = re.findall(r"\\ref\{([^}]+)\}", manuscript)
    check(len(labels) == len(set(labels)) and set(refs) <= set(labels), "Cross-references")
    check(r"\usepackage{icml2027}" in main and r"\icmlauthor{Anonymous Authors}" in main,
          "Review style")
    check("github.com/" not in manuscript + bib, "Repository link in paper")
    check(len(data) == 12, "Changed pilot inventory")
    total_inputs = 1 + len(previous)
    check("initial fully masked slot-zero argmax" in " ".join(results.split())
          and "Initial counts correct" in routing,
          "Incorrect initial top-1 description")
    print(f"{len(data) - 1} pilot aggregates, one synthetic order probe and "
          f"{total_inputs} additional unique records, {table_count} tables, "
          f"{data_rows} rows, {len(keys)} citations verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase-a", type=Path, default=ROOT.parents[1] / "results/icml2027/phase-a")
    verify(parser.parse_args().phase_a)
