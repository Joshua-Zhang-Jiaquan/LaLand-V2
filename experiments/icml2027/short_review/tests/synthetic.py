"""All rows are fabricated. No corpus, network, benchmark scorer or model is used."""

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
from functools import lru_cache
from io import BytesIO
import json

from benchmark_adapters import compare
from benchmark_adapters.protocol import _request_digest
from benchmark_adapters.render import CHOICE, canonical, digest as sha256, source
from benchmark_adapters.tests.test_render import ENCODER, bundle, fields, fixture_registry
from benchmark_review import review as grid
from benchmark_review.tests.synthetic import _upstream, _packet, ROLES, CANARY
from confirmation import contract
from evaluation.long_context import digest
from short_review import preflight as p


def _counts(name):
    kept = 500 if name == "math_500" else 6
    native = source(name).get("expected_rows", kept)
    return [native, native - kept]


@lru_cache(maxsize=1)
def _split():
    parts = {}
    for name in p.SUITES:
        native, excluded = _counts(name)
        cases, omitted, roster = bytearray(), bytearray(), bytearray()
        items = []
        for i in range(native):
            key = f"{CANARY}-{name}-{i:05d}"
            cluster = f"family-{max(i-3,0)}"
            roster += canonical([key, cluster]) + b"\n"
            row = dict(source_id=key, cluster=cluster)
            if i >= native - excluded:
                omitted += canonical(dict(row, exclusion="0" * 64)) + b"\n"
                continue
            display = fields(name)
            display[next(iter(display))] += f" {i:04d}"
            target = i % 2 if name in CHOICE else [str(i)]
            items.append((key, cluster, display, target))
            cases += canonical(dict(row, fields=display, answer=target)) + b"\n"
        descriptor = dict(inventory=sha256(roster), cases=sha256(cases), exclusions=sha256(omitted))
        parts[name] = (descriptor, items, bytes(cases + omitted))
    return parts


def make(
    track="base", stage="transfer", basis="positions", external=False, conflict=None, drift=False
):
    upstream, handoff, reference, models = deepcopy(_upstream(stage))
    snapshots = dict(
        base=reference["snapshot"],
        post=dict(model="Qwen/Qwen3.5-35B-A3B", revision="c" * 40, checkpoint="d" * 64),
    )
    reference["snapshot"] = snapshots[track]
    intent = dict(
        protocol=p.VERSION,
        coverage="declared_subset",
        analysis=p.analysis_id(),
        upstream=contract.intent_id(upstream),
        basis=basis,
        track=track,
        kind="external" if external else "internal",
        fixture=True,
        device="cpu",
        minimum_clusters=2,
        controls={"hybrid": upstream["control"]},
        control="hybrid",
        efficient="hybrid",
        reference=reference,
        references=snapshots,
        templates={k: digest(k) for k in p.SUITES},
        counts={k: _counts(k) for k in p.SUITES},
    )
    if track == "post":
        intent["post_training"] = dict(
            tokens=500, data=digest("post-data"), protocol=digest("post-recipe")
        )
        for seed, roles in models.items():
            for role in ("candidate", "hybrid"):
                m = roles[role]
                m["post_training"] = dict(
                    base_checkpoint=m["checkpoint"], **intent["post_training"]
                )
                m["checkpoint"] = digest([role, seed, "post"])
    registered = digest(intent)
    seeds, variants = p.verify_intent(
        intent, registered=registered, upstream=upstream, handoff=handoff
    )
    specs, manifest, exports, streams = [], {}, {}, {}
    for v in variants:
        descriptor, items, rows = _split()[v.suite]
        manifest[v.suite] = deepcopy(descriptor)
        enc = {}
        for token in (upstream["tokenizer"], reference["tokenizer"]):
            enc[token], req, tar = bundle(v, items, replace(ENCODER, tokenizer_sha256=token))
        spec = fixture_registry(v, enc[token])["suites"][0]
        spec["protocol"].update(
            track=track,
            references=snapshots,
            reference_tokenizer_sha256=reference["tokenizer"],
            exclusions_sha256=descriptor["exclusions"],
            encoders={
                k: fixture_registry(v, r)["suites"][0]["protocol"]["encoders"][k]
                for k, r in enc.items()
            },
        )
        specs.append(spec)
        exports[v.suite] = enc
        streams[v.suite] = (rows, req, tar)
    registry = canonical(dict(version=1, state="locked", suites=specs))
    panel = dict(
        intent=registered,
        registry=sha256(registry),
        training_review=digest("test"),
        models=models,
        sources=manifest,
        exports=exports,
    )
    locked = digest(panel)
    store, receipts = {}, {}
    for address in grid.addresses(len(variants), seeds, ROLES):
        slot, seed, role, batch = address
        v = variants[slot]
        model = models[str(seeds[0] if seed is None else seed)][role]
        rec = exports[v.suite][model["tokenizer"]]
        _, req, tar = streams[v.suite]
        predictions, credits = [], []
        for j, row in enumerate(req.splitlines()):
            correct = (j < 4) == (role == "candidate")
            if seed == 44 or (drift and batch == 8 and role == "candidate" and j == 1):
                correct = not correct
            item = json.loads(row)
            if v.suite in CHOICE:
                k = j % 2 if correct else 1 - j % 2
                outcome = dict(
                    text=item["choices"][k],
                    choice=k,
                    nll=[0.1 if i == k else 0.9 for i in range(len(item["choices"]))],
                )
                credits.append(int(not correct if conflict == "choice" and j == 0 else correct))
            else:
                outcome = dict(text=str(j) if correct else "wrong", tokens=1, eos=True)
                credits.append(0.75 if correct else 0.25)
                if conflict == "math" and role == "candidate" and batch == 8 and j == 0:
                    credits[-1] = 0.5
            predictions.append(dict(id=item["id"], request=_request_digest(item), **outcome))
        count = len(predictions)
        prediction = dict(
            pin=specs[slot],
            registry=sha256(registry),
            track=track,
            tokenizer=rec["tokenizer_sha256"],
            eos=rec["eos"],
            batch=batch,
            device="cpu",
            post_training=model.get("post_training"),
            predictions=predictions,
            timings=[
                dict(batch=min(batch, count - i), prompt=rec["min_prompt"], seconds=0.1)
                for i in range(0, count, batch)
            ],
        )
        if role == "qwen":
            prediction.update(**reference["snapshot"], fixture=True, gpus=0)
        else:
            prediction.update(checkpoint=model["checkpoint"])
        external_bytes = _packet(prediction, credits) if external else None
        official_sha = sha256(external_bytes) if external else None
        grade = compare.grade_cell(
            prediction,
            registry=registry,
            trusted_sha256=panel["registry"],
            variant=v,
            prepared=rec,
            requests=BytesIO(req),
            targets=BytesIO(tar),
            official_bytes=external_bytes,
            official_sha256=official_sha,
        )
        receipts[grid.cell_id(*address)] = dict(
            official_sha256=official_sha, grade_sha256=digest(grade)
        )
        store[address] = dict(prediction=prediction, official_bytes=external_bytes)
    evidence = dict(panel=locked, cells=receipts)
    args = dict(
        intent=intent,
        registered=registered,
        upstream=upstream,
        handoff=handoff,
        panel=panel,
        locked=locked,
        registry=registry,
        evidence=evidence,
        expected=digest(evidence),
        sources=p.source_pin(intent, manifest),
        checkpoints=p.checkpoint_pin(intent, panel["training_review"], models),
    )
    return args, {name: r[0] for name, r in streams.items()}, store


def callbacks(sources, store, events):
    @contextmanager
    def open_sources(name):
        events.append(name)
        yield BytesIO(sources[name])

    @contextmanager
    def reader(*address):
        events.append(address)
        yield store[address]

    return dict(open_sources=open_sources, reader=reader)
