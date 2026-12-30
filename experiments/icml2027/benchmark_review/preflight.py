"""Case-free checks for a complete benchmark panel. No case or prediction loader."""

from pathlib import Path

import benchmark_adapters
from benchmark_adapters import compare
from benchmark_adapters.protocol import verify_release
from benchmark_adapters.reference import reference_pin
from benchmark_adapters.render import LONG, Variant, digest as sha256
from benchmarks import verify
from benchmarks.verify import check
from confirmation import contract
from evaluation import benchmark, decision
from evaluation.long_context import digest, is_hash

VERSION = "paired-long-review-v2"


def analysis_id():
    """Bind this package, benchmark scorer, source ledger verifier and upstream analysis."""
    files = {}
    for path in (Path(__file__), Path(benchmark_adapters.__file__)):
        for p in path.parent.glob("*.py"):
            files[p.parent.name + "/" + p.name] = sha256(p.read_bytes())
    for module in (verify, benchmark):
        files[module.__name__] = sha256(Path(module.__file__).read_bytes())
    return digest(dict(files=files, upstream=contract.analysis_id()))


def checkpoint_pin(intent, training_review, models):
    """Use independently approved training and reference receipts to derive this pin."""
    return digest(
        dict(
            upstream=intent["upstream"],
            basis=intent["basis"],
            track=intent["track"],
            review=training_review,
            models=models,
        )
    )


def verify_intent(intent, *, registered, upstream, handoff):
    """Check the public registration before a custodian supplies any export metadata."""
    check(
        digest(intent) == registered
        and intent["protocol"] == VERSION
        and intent["analysis"] == analysis_id()
        and not set(upstream).intersection(contract.PRIVATE_PINS),
        "unregistered or non-public proposal",
    )
    seeds = contract.verify_intent(upstream, registered=intent["upstream"])
    pair = {k: upstream[k] for k in contract.ROLES}
    if upstream["stage"] == "confirmation":
        check(
            digest(handoff) == upstream["selection"] and handoff["selected"] == pair,
            "development nomination mismatch",
        )
    else:
        check(
            digest(handoff) == upstream["previous"]
            and handoff["selection"] == upstream["selection"]
            and handoff["transfer"] == pair
            and handoff["stage"] == "confirmation"
            and handoff["approved_for_transfer"] is True
            and all(is_hash(handoff[k]) for k in ("protocol", "review_sha256")),
            "unapproved transfer pair",
        )
    controls = intent["controls"]
    check(
        type(controls) is dict
        and set(controls) <= set(compare.FAMILIES)
        and len(set(controls.values())) == len(controls)
        and all(is_hash(k) and k != pair["candidate"] for k in controls.values())
        and controls.get(intent["control"]) == pair["control"]
        and controls.get(intent["efficient"]) == upstream["serving"]["efficient"],
        "missing nominated or efficient control",
    )
    check(
        intent["basis"] in decision.BASES
        and intent["kind"] in ("internal", "external")
        and intent["track"] in ("base", "post")
        and intent["suite"] in LONG
        and type(intent["fixture"]) is bool
        and type(intent["device"]) is str
        and (intent["device"] == "cpu" if intent["fixture"] else "H100" in intent["device"])
        and type(intent["minimum_clusters"]) is int
        and intent["minimum_clusters"] >= 2
        and intent["pairing"] in ("same_sources", "disjoint"),
        "unregistered metric, hardware or sampling rule",
    )
    post = intent.get("post_training")
    if intent["track"] == "post":
        check(
            type(post) is dict
            and set(post) == {"tokens", "protocol", "data"}
            and type(post["tokens"]) is int
            and post["tokens"] > 0
            and all(is_hash(post[k]) for k in ("protocol", "data")),
            "unregistered post-training recipe",
        )
    else:
        check(post is None, "post-training recipe on the base track")
    ref = intent["reference"]
    reference_pin({intent["track"]: ref["snapshot"]}, intent["track"])
    check(is_hash(ref["tokenizer"]), "reference tokenizer")
    caps = intent["caps"]
    strata = intent["strata"]
    check(
        type(caps) is list
        and caps
        and all(type(n) is int and n > 0 for n in caps)
        and sorted(set(caps)) == caps
        and type(strata) is list
        and strata
        and all(s["language"] in ("en", "zh", "mixed") for s in strata)
        and len({(s["task"], s["language"]) for s in strata}) == len(strata),
        "invalid length or task grid",
    )
    variants = [
        Variant(intent["suite"], s["task"], s["language"], s["template"], n)
        for s in strata
        for n in caps
    ]
    return seeds, variants


def _models(intent, upstream, seeds, models):
    """Bind every base checkpoint to the registered variants and paired orders."""
    check(set(models) == {str(s) for s in seeds}, "missing or extra seed")
    seen = set()
    run_ids, specifications = set(), {}
    for seed in seeds:
        roles = models[str(seed)]
        pair = upstream["runs"][str(seed)]
        check(
            set(roles) == {"qwen", "candidate", *intent["controls"]}
            and roles["qwen"] == intent["reference"],
            "missing role or changed reference",
        )
        for role, variant in dict(candidate=upstream["candidate"], **intent["controls"]).items():
            t = roles[role]["training"]
            check(
                roles[role]["tokenizer"] == upstream["tokenizer"]
                and t["inventory"] == upstream["inventory"]
                and type(t["seed"]) is int
                and t["seed"] == seed
                and t["order"] == pair["order"]
                and t["variant"] == variant
                and is_hash(t["source"])
                and t["decoder"] in ("diffusion", "ar")
                and type(t["run_id"]) is str
                and t["run_id"].strip()
                and t["run_id"] not in run_ids
                and all(type(t[k]) is int for k in ("rounds", "parameters", "positions", "step"))
                and all(contract._measurement(t[k]) for k in ("hours", "executed_flops")),
                "unmatched training registration",
            )
            run_ids.add(t["run_id"])
            identity = tuple(t[k] for k in ("source", "decoder", "rounds", "parameters"))
            check(
                specifications.setdefault(role, identity) == identity, "model changed across seeds"
            )
            if role in ("candidate", intent["control"]):
                arm = "candidate" if role == "candidate" else "control"
                spec = upstream["models"][arm]
                check(
                    t["run_id"] == pair[arm]
                    and all(t[k] == spec[k] for k in ("rounds", "decoder", "parameters", "source")),
                    "wrong nominated training lineage",
                )
            for key in ("checkpoint", "cost_trace"):
                check(t[key] not in seen, "reused model or trace across roles or seeds")
                seen.add(t[key])
            if intent["track"] == "post":
                check(
                    all(
                        roles[role]["post_training"][k] == x
                        for k, x in intent["post_training"].items()
                    ),
                    "changed post-training recipe across seeds or roles",
                )
                check(roles[role]["checkpoint"] not in seen, "reused post-training model")
                seen.add(roles[role]["checkpoint"])
            if intent["basis"] == "gpu_hours":
                check(
                    1
                    <= t["hours"] / upstream["trainer_hours"]
                    <= 1 + upstream["hour_tolerance"] + 1e-12,
                    "missed preregistered trainer-hour crossing",
                )


def preflight(intent, *, registered, upstream, handoff, panel, locked, registry, checkpoints):
    """Verify all releases before opening even the first request, target or prediction."""
    seeds, variants = verify_intent(
        intent, registered=registered, upstream=upstream, handoff=handoff
    )
    check(
        digest(panel) == locked
        and panel["intent"] == registered
        and is_hash(panel["training_review"])
        and checkpoints == checkpoint_pin(intent, panel["training_review"], panel["models"])
        and type(registry) is bytes
        and sha256(registry) == panel["registry"]
        and len(panel["sampling"]) == len(panel["exports"]) == len(variants)
        and all(is_hash(x) for x in panel["sampling"]),
        "changed or incomplete panel or checkpoint lock",
    )
    models = panel["models"]
    _models(intent, upstream, seeds, models)
    reference = intent["reference"]
    tokenizers = {upstream["tokenizer"], reference["tokenizer"]}
    plans, seen, independent = [], set(), set()
    previous = None
    for variant, receipts in zip(variants, panel["exports"], strict=True):
        check(set(receipts) == tokenizers, "incomplete tokenizer panel")
        for tokenizer, receipt in receipts.items():
            spec = verify_release(
                variant, receipt, registry=registry, trusted_sha256=panel["registry"]
            )
            p = spec["protocol"]
            check(
                receipt["tokenizer_sha256"] == tokenizer
                and receipt["clusters"] >= intent["minimum_clusters"]
                and receipt["max_prompt"] <= variant.native_prompt_cap
                and p["track"] == intent["track"]
                and p["reference_tokenizer_sha256"] == reference["tokenizer"]
                and reference_pin(p["references"], p["track"]) == reference["snapshot"],
                "insufficient clusters or changed decoder, track or reference",
            )
        rec = receipts[upstream["tokenizer"]]
        export = rec["export_sha256"]
        sample = panel["sampling"][len(plans)]
        unit = (sample, rec["count"], rec["clusters"])
        if intent["pairing"] == "same_sources" and len(plans) % len(intent["caps"]):
            check(unit == previous, "changed longitudinal sampling contract")
        else:
            check(sample not in independent, "reused independent cohort")
            independent.add(sample)
        previous = unit
        check(
            {r["export_sha256"] for r in receipts.values()} == {export} and export not in seen,
            "reused or mismatched export",
        )
        seen.add(export)
        by_seed = {}
        for seed in seeds:
            plan = dict(
                protocol="paired-export-v1",
                registry=panel["registry"],
                export_sha256=export,
                roles=models[str(seed)],
                bands=upstream["bands"],
                **{
                    k: intent[k]
                    for k in ("kind", "fixture", "suite", "device", "basis", "track", "efficient")
                },
            )
            # Reuse the per-export contract, including matching and post-training provenance.
            result = compare.review({}, plan=plan, trusted_sha256=digest(plan), attestations={})
            if plan["basis"] == "gpu_hours":
                check(
                    all(
                        t["hours"]["relative_to_lower"] <= upstream["hour_tolerance"] + 1e-12
                        for t in result["training"].values()
                    ),
                    "unmatched trainer-hour tolerance",
                )
            by_seed[seed] = plan
        plans.append(by_seed)
    return seeds, variants, plans
