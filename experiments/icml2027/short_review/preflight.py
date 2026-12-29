"""Public nomination and complete locked-panel checks before any witness is opened."""

from pathlib import Path

from benchmark_adapters import compare
from benchmark_adapters.protocol import ENCODER_FIELDS, verify_release
from benchmark_adapters.reference import reference_pin
from benchmark_adapters.render import CHOICE, MATH, SOURCE_SHA256, Variant, digest as sha256, source
from benchmark_review import preflight as long
from benchmarks.verify import EXPECTED, check
from confirmation import contract
from evaluation import decision
from evaluation.long_context import digest, is_hash


VERSION = "paired-short-review-v1"
SUITES = tuple(k for k in EXPECTED if k in CHOICE or k in MATH)
ZH = ("ceval", "cmmlu", "cmath")


def analysis_id():
    files = {p.name: sha256(p.read_bytes()) for p in Path(__file__).parent.glob("*.py")}
    return digest(dict(files=files, ledger=SOURCE_SHA256, upstream=long.analysis_id()))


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


def source_pin(intent, manifest):
    """Derive from the original independently normalized splits before model scoring."""
    return digest(dict(ledger=SOURCE_SHA256, templates=intent["templates"], sources=manifest))


def verify_intent(intent, *, registered, upstream, handoff):
    check(
        digest(intent) == registered
        and intent["protocol"] == VERSION
        and intent["analysis"] == analysis_id()
        and not set(upstream).intersection(contract.PRIVATE_PINS),
        "invalid public intent",
    )
    seeds = contract.verify_intent(upstream, registered=intent["upstream"])
    pair = {role: upstream[role] for role in contract.ROLES}
    if upstream["stage"] == "confirmation":
        check(
            digest(handoff) == upstream["selection"] and handoff["selected"] == pair,
            "unselected pair",
        )
    else:
        check(
            digest(handoff) == upstream["previous"]
            and handoff["selection"] == upstream["selection"]
            and handoff["stage"] == "confirmation"
            and handoff["approved_for_transfer"] is True
            and handoff["transfer"] == pair
            and all(is_hash(handoff[k]) for k in ("protocol", "review_sha256")),
            "unapproved transfer",
        )
    c = intent["controls"]
    check(
        set(c) <= set(compare.FAMILIES)
        and c[intent["control"]] == upstream["control"]
        and c[intent["efficient"]] == upstream["serving"]["efficient"]
        and len(set(c.values())) == len(c)
        and all(is_hash(v) and v != pair["candidate"] for v in c.values()),
        "unmatched comparator",
    )
    track = intent["track"]
    ref = intent["reference"]
    check(
        set(intent["references"]) == {"base", "post"}
        and reference_pin(intent["references"], track) == ref["snapshot"]
        and is_hash(ref["tokenizer"]),
        "wrong Qwen track",
    )
    check(
        intent["kind"] in ("internal", "external")
        and intent["basis"] in decision.BASES
        and type(intent["fixture"]) is bool
        and type(intent["device"]) is str
        and (intent["device"] == "cpu" if intent["fixture"] else "H100" in intent["device"])
        and type(intent["minimum_clusters"]) is int
        and intent["minimum_clusters"] >= 2,
        "unsupported review",
    )
    post = intent.get("post_training")
    if track == "base":
        check(post is None, "post-training on base track")
    else:
        check(
            set(post) == {"tokens", "protocol", "data"}
            and type(post["tokens"]) is int
            and post["tokens"] > 0
            and all(is_hash(post[k]) for k in ("protocol", "data")),
            "post-training protocol missing",
        )
    check(
        set(intent["templates"]) == set(intent["counts"]) == set(SUITES) == set(CHOICE) | set(MATH),
        "incomplete short panel",
    )
    variants = []
    for name in SUITES:
        native, excluded = intent["counts"][name]
        expected = 500 if name == "math_500" else source(name).get("expected_rows", native)
        check(
            type(native) is int
            and native == expected
            and type(excluded) is int
            and excluded >= 0
            and native - excluded >= intent["minimum_clusters"]
            and (name != "math_500" or excluded == 0),
            "invalid split denominator",
        )
        variants.append(
            Variant(name, name, "zh" if name in ZH else "en", intent["templates"][name])
        )
    filtered = any(intent["counts"][name][1] > 0 for name in SUITES)
    check(
        intent["coverage"] == ("declared_subset" if filtered else "full_split"),
        "unlabeled exclusions",
    )
    return seeds, variants


def _release(intent, panel, variant, registry, tokenizers):
    name = variant.suite
    recs = panel["exports"][name]
    descriptor = panel["sources"][name]
    check(
        set(recs) == tokenizers
        and set(descriptor) == {"inventory", "cases", "exclusions"}
        and all(is_hash(v) for v in descriptor.values()),
        "missing source or tokenizer commitment",
    )
    exports = set()
    for token, rec in recs.items():
        spec = verify_release(variant, rec, registry=registry, trusted_sha256=panel["registry"])
        p = spec["protocol"]
        check(
            rec["tokenizer_sha256"] == token
            and all(type(rec[k]) is int for k in ENCODER_FIELDS)
            and 0 <= rec["eos"] < rec["text_vocab"]
            and type(rec["clusters"]) is int
            and rec["clusters"] >= intent["minimum_clusters"]
            and type(rec["count"]) is int
            and [p["source_rows"], p["excluded_rows"]] == intent["counts"][name]
            and p["exclusions_sha256"] == descriptor["exclusions"]
            and p["track"] == intent["track"]
            and p["reference_tokenizer_sha256"] == intent["reference"]["tokenizer"]
            and reference_pin(p["references"], p["track"]) == intent["reference"]["snapshot"]
            and all(intent["references"][t] == s for t, s in p["references"].items()),
            "wrong release",
        )
        exports.add(spec["export_sha256"])
    check(len(exports) == 1, "unequal rendered prompts")
    return exports.pop()


def preflight(
    intent, *, registered, upstream, handoff, panel, locked, registry, checkpoints, sources
):
    seeds, variants = verify_intent(
        intent, registered=registered, upstream=upstream, handoff=handoff
    )
    models = panel["models"]
    check(
        digest(panel) == locked
        and panel["intent"] == registered
        and type(registry) is bytes
        and sha256(registry) == panel["registry"]
        and is_hash(panel["training_review"])
        and checkpoints == checkpoint_pin(intent, panel["training_review"], models)
        and sources == source_pin(intent, panel["sources"])
        and set(panel["sources"]) == set(panel["exports"]) == set(SUITES),
        "different panel, independent checkpoint roster or source pin",
    )
    long._models(intent, upstream, seeds, models)
    tokens = {upstream["tokenizer"], intent["reference"]["tokenizer"]}
    forbidden = {x["checkpoint"] for x in intent["references"].values()}
    for group in models.values():
        for role, m in group.items():
            if role != "qwen":
                check(
                    forbidden.isdisjoint((m["checkpoint"], m["training"]["checkpoint"])),
                    "internal and Qwen checkpoints overlap",
                )
    plans = []
    for v in variants:
        export = _release(intent, panel, v, registry, tokens)
        by_seed = {}
        for seed in seeds:
            plan = dict(
                protocol="paired-export-v1",
                registry=panel["registry"],
                suite=v.suite,
                export_sha256=export,
                roles=models[str(seed)],
                bands=upstream["bands"],
                **{
                    k: intent[k]
                    for k in ("kind", "fixture", "basis", "device", "track", "efficient")
                },
            )
            if not plans:
                # Models and budget basis are constant across all 14 exports.
                matches = compare.review(
                    {}, plan=plan, trusted_sha256=digest(plan), attestations={}
                )["training"]
                if intent["basis"] == "gpu_hours":
                    check(
                        all(
                            r["hours"]["relative_to_lower"] <= upstream["hour_tolerance"] + 1e-12
                            for r in matches.values()
                        ),
                        "clock drift",
                    )
            by_seed[seed] = plan
        plans.append(by_seed)
    return seeds, variants, plans
