"""Syntactic fixtures. All identifiers, prompts, credits and manifests are invented."""

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
from functools import lru_cache
from io import BytesIO
import json

from benchmark_adapters.compare import grade_cell
from benchmark_adapters.protocol import _request_digest
from benchmark_adapters.render import canonical, digest as sha256
from benchmark_adapters.tests.test_reference import SNAPSHOT
from benchmark_adapters.tests.test_render import ENCODER, bundle, fields, fixture_registry
from confirmation import contract, selection
from confirmation.tests.test_review import fixture
from evaluation.long_context import digest
from benchmark_review import preflight as p
from benchmark_review.review import addresses, cell_id

CANARY = "never-disclose-fabricated-913"
ROLES = ("candidate", "hybrid", "qwen")


@lru_cache(maxsize=2)
def _upstream(stage):
    x = fixture(stage)
    upstream = {k: v for k, v in x["lock"].items() if k not in contract.PRIVATE_PINS}
    handoff = (
        x["previous"]
        if stage == "transfer"
        else selection.score(x["nominees"], expected_sha256=upstream["shortlist"])
    )
    reference = dict(snapshot=SNAPSHOT, tokenizer="a" * 64)
    models = {}
    for pair in x["comparisons"]["positions"]:
        record = {"qwen": reference}
        for label, role in (("candidate", "candidate"), ("control", "hybrid")):
            arm = pair[label]
            record[role] = {k: arm[k] for k in ("training", "checkpoint", "tokenizer")}
        models[str(pair["seed"])] = record
    return upstream, handoff, reference, models


def _packet(prediction, credits):
    pin = prediction["pin"]
    packet = dict(
        prediction_sha256=digest(prediction),
        scorer_sha256=pin["scorer_sha256"],
        revision=pin["scorer"]["revision"],
        export_sha256=pin["export_sha256"],
        items=[
            dict(id=row["id"], credit=c)
            for row, c in zip(prediction["predictions"], credits, strict=True)
        ],
        official={CANARY: 42.0},
    )
    for k in (
        "scorer_environment_sha256",
        "scorer_config_sha256",
        "grading_rules_sha256",
        "targets_sha256",
    ):
        packet[k] = pin["protocol"][k]
    return canonical(packet)


def make(
    *,
    stage="transfer",
    suite="babilong",
    pairing="same_sources",
    external=False,
    track="base",
    languages=("en",),
    caps=(1024, 2048),
    drift=None,
):
    upstream, handoff, ref, models = deepcopy(_upstream(stage))
    intent = dict(
        protocol=p.VERSION,
        analysis=p.analysis_id(),
        upstream=contract.intent_id(upstream),
        basis="positions",
        track=track,
        kind="external" if external else "internal",
        suite=suite,
        fixture=True,
        device="cpu",
        minimum_clusters=2,
        pairing=pairing,
        controls={"hybrid": upstream["control"]},
        control="hybrid",
        efficient="hybrid",
        reference=ref,
        caps=list(caps),
        strata=[
            dict(language=lang, task=f"{CANARY}-{i}", template=digest(i))
            for i, lang in enumerate(languages)
        ],
    )
    if track == "post":
        ref["snapshot"]["model"] = ref["snapshot"]["model"].removesuffix("-Base")
        intent["post_training"] = dict(tokens=500, protocol=digest("recipe"), data=digest("set"))
        for seed, candidates in models.items():
            for role in ("candidate", "hybrid"):
                model = candidates[role]
                model["post_training"] = dict(
                    base_checkpoint=model["checkpoint"], **intent["post_training"]
                )
                model["checkpoint"] = digest(["post", seed, role])
    registered = digest(intent)
    seeds, variants = p.verify_intent(
        intent, registered=registered, upstream=upstream, handoff=handoff
    )
    exports, specs, streams, sampling = [], [], [], []
    for slot, v in enumerate(variants):
        group = slot // len(caps)
        shift = slot % len(caps)
        prefix = f"{CANARY}-{group}"
        if pairing == "disjoint":
            prefix += f"-{shift}"
        rows = []
        for j in range(6):
            source = f"{prefix}-item-{j}"
            cluster = f"{prefix}-unit-{max(0,j-3)}"
            key = "A" if suite == "longbench_v2" else CANARY
            if slot == 1 and j == 0:
                if drift == "partial":
                    cluster = f"{CANARY}-{group}-0-unit-0"
                if drift == "source":
                    source += "-wrong"
                if drift == "cluster":
                    cluster = f"{prefix}-unit-1"
                if drift == "target":
                    key += "-wrong"
            rows.append((source, cluster, fields(suite), [key]))
        sampling.append(digest({digest(src): (digest(c), digest(a)) for src, c, _, a in rows}))
        bindings = {}
        for token in (upstream["tokenizer"], ref["tokenizer"]):
            rec, req, tar = bundle(v, rows, replace(ENCODER, tokenizer_sha256=token))
            bindings[token] = rec
        spec = fixture_registry(v, rec)["suites"][0]
        spec["protocol"].update(
            reference_tokenizer_sha256=ref["tokenizer"],
            references={track: ref["snapshot"]},
            track=track,
            encoders={
                k: fixture_registry(v, r)["suites"][0]["protocol"]["encoders"][k]
                for k, r in bindings.items()
            },
        )
        exports.append(bindings)
        specs.append(spec)
        streams.append((req, tar))
    registry = canonical(dict(version=1, state="locked", suites=specs))
    panel = dict(
        intent=registered,
        registry=sha256(registry),
        training_review=digest("synthetic"),
        models=models,
        exports=exports,
        sampling=sampling,
    )
    locked = digest(panel)
    store, receipts = {}, {}
    for address in addresses(len(variants), seeds, ROLES):
        slot, seed, role, batch = address
        spec = specs[slot]
        model = models[str(seeds[0] if seed is None else seed)][role]
        rec = exports[slot][model["tokenizer"]]
        req, tar = streams[slot]
        predictions, credits = [], []
        for j, raw in enumerate(req.splitlines()):
            item = json.loads(raw)
            # Four questions share the first source cluster. The other two are independent.
            correct = j < 4 if role == "candidate" else j >= 4
            if seed == 44:
                correct = not correct
            text = ("A" if suite == "longbench_v2" else CANARY) if correct else "wrong"
            predictions.append(
                dict(id=item["id"], request=_request_digest(item), text=text, tokens=1, eos=True)
            )
            credits.append(0.75 if correct else 0.25)
        pred = dict(
            pin=spec,
            registry=sha256(registry),
            track=track,
            tokenizer=rec["tokenizer_sha256"],
            eos=rec["eos"],
            batch=batch,
            device="cpu",
            post_training=model.get("post_training"),
            predictions=predictions,
            timings=[
                dict(batch=min(batch, 6 - i), prompt=rec["min_prompt"], seconds=0.1)
                for i in range(0, 6, batch)
            ],
        )
        if role == "qwen":
            pred.update(**ref["snapshot"], fixture=True, gpus=0)
        else:
            pred["checkpoint"] = model["checkpoint"]
        raw_score = _packet(pred, credits) if external else None
        official_sha = sha256(raw_score) if external else None
        grade = grade_cell(
            pred,
            registry=registry,
            trusted_sha256=panel["registry"],
            variant=variants[slot],
            prepared=rec,
            requests=BytesIO(req),
            targets=BytesIO(tar),
            official_bytes=raw_score,
            official_sha256=official_sha,
        )
        receipts[cell_id(*address)] = dict(grade_sha256=digest(grade), official_sha256=official_sha)
        store[address] = dict(prediction=pred, requests=req, targets=tar, official_bytes=raw_score)
    evidence = dict(panel=locked, cells=receipts)
    args = dict(
        intent=intent,
        upstream=upstream,
        handoff=handoff,
        registered=registered,
        panel=panel,
        locked=locked,
        registry=registry,
        checkpoints=p.checkpoint_pin(intent, panel["training_review"], models),
        evidence=evidence,
        expected=digest(evidence),
    )
    return args, store


def reader(store, seen):
    @contextmanager
    def open_cell(*address):
        seen.append(address)
        row = store[address]
        yield dict(row, requests=BytesIO(row["requests"]), targets=BytesIO(row["targets"]))

    return open_cell


def repin(args):
    """Recommit a synthetic edit to exercise structural checks separately from integrity."""
    args["registered"] = args["panel"]["intent"] = digest(args["intent"])
    args["locked"] = args["evidence"]["panel"] = digest(args["panel"])
    args["expected"] = digest(args["evidence"])
