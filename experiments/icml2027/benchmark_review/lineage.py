"""Build the private checkpoint roster from reviewed training evidence before export."""

from copy import deepcopy

from benchmark_adapters import compare
from benchmarks.verify import check
from confirmation import contract
from evaluation import decision
from evaluation.long_context import digest, is_hash
from . import preflight as long


FIELDS = {
    "run_id",
    "source",
    "seed",
    "variant",
    "decoder",
    "rounds",
    "parameters",
    "inventory",
    "order",
    "world",
    "precision",
    "cost_trace",
    "step",
    "positions",
    "hours",
    "executed_flops",
    "checkpoint",
}
VARIABLE = {"step", "positions", "hours", "executed_flops", "checkpoint"}


def _keys(obj, fields):
    check(type(obj) is dict and set(obj) == set(fields), "incomplete or unexpected lineage fields")


def _claim(owners, pin, identity):
    check(
        is_hash(pin) and owners.setdefault(pin, identity) == identity, "reused checkpoint or trace"
    )


def _receipt(row, owners):
    _keys(row, FIELDS)
    check(
        all(
            type(row[k]) is int
            for k in ("seed", "step", "positions", "parameters", "world", "rounds")
        )
        and all(contract._measurement(row[k]) for k in ("hours", "executed_flops")),
        "invalid training measurement",
    )
    _claim(owners, row["checkpoint"], (row["run_id"], row["step"]))
    _claim(owners, row["cost_trace"], (row["run_id"], "cost"))


def _training(training, upstream, seeds, owners):
    records, histories = training["records"], training["histories"]
    keys = set(map(str, seeds))
    _keys(records, decision.BASES)
    _keys(histories, keys)
    pairs = {}
    for basis, records_by_seed in records.items():
        _keys(records_by_seed, keys)
        pairs[basis] = []
        for seed in seeds:
            arms = records_by_seed[str(seed)]
            _keys(arms, contract.ROLES)
            for t in arms.values():
                _receipt(t, owners)
            match = decision.training_match(
                arms["candidate"],
                arms["control"],
                basis,
                upstream["bands"],
                upstream["hour_tolerance"],
            )
            check(match["matched"], "unmatched training budgets")
            pairs[basis].append(dict(seed=seed, **{k: dict(training=t) for k, t in arms.items()}))

    for key in keys:
        history = histories[key]
        _keys(history, (*contract.ROLES, "crossing"))
        crossing = history["crossing"]
        check(
            type(crossing["max_relative_overshoot"]) in (int, float)
            and type(crossing["tolerance"]) in (int, float)
            and contract._measurement(crossing["requested_trainer_hours"])
            and all(
                all(type(cp[k]) is int for k in ("stage", "step", "positions"))
                and contract._measurement(cp["hours"])
                for cp in crossing["checkpoints"]
            ),
            "invalid crossing record",
        )
        for role in contract.ROLES:
            a, b = (records[basis][key][role] for basis in ("positions", "gpu_hours"))
            check(
                all(a[k] == b[k] for k in FIELDS - VARIABLE)
                and (b["step"] < a["step"] or digest(a) == digest(b)),
                "changed identity between budgets",
            )
            for stage in history[role]["stages"]:
                check(
                    all(type(stage[k]) is int for k in ("step", "width", "positions")),
                    "invalid stage cursor",
                )
                _claim(owners, stage["checkpoint"], (a["run_id"], stage["step"]))
    # Recompute all development gates from the independently committed stage records.
    for row in contract.histories(pairs, upstream, histories):
        check(
            row["cost"]["within_target"]
            and (upstream["stage"] != "transfer" or row["cost"]["both_exposed_524k"])
            and all(row[role]["complete"] and row[role]["passed"] for role in contract.ROLES),
            "failed crossing or incomplete training qualification",
        )


def _models(intent, upstream, seeds, records, templates, owners):
    _keys(templates, ("upstream", "basis", "track", "roles"))
    _keys(templates["roles"], map(str, seeds))
    check(all(templates[k] == intent[k] for k in ("upstream", "basis", "track")), "wrong template")
    _keys(intent["reference"], ("snapshot", "tokenizer"))
    source = {"candidate": "candidate", intent["control"]: "control"}
    post = intent["track"] == "post"
    models = {}
    for key, roster in templates["roles"].items():
        _keys(roster, ("qwen", "candidate", *intent["controls"]))
        group = models[key] = dict(qwen=deepcopy(roster["qwen"]))
        for role in ("candidate", *intent["controls"]):
            item = roster[role]
            fields = {"checkpoint", "post_training"} if post else set()
            if role not in source:
                fields.add("training")
            _keys(item, fields)
            if role in source:
                t = records[key][source[role]]
            else:
                t = item["training"]
                _receipt(t, owners)
            model = group[role] = dict(
                training=deepcopy(t), tokenizer=upstream["tokenizer"], checkpoint=t["checkpoint"]
            )
            if post:
                _keys(item["post_training"], ("base_checkpoint", "data", "protocol", "tokens"))
                _claim(owners, item["checkpoint"], (t["run_id"], "post"))
                model.update(
                    checkpoint=item["checkpoint"], post_training=deepcopy(item["post_training"])
                )

    long._models(intent, upstream, seeds, models)
    for group in models.values():
        matches = compare._models(
            dict(
                roles=group,
                bands=upstream["bands"],
                basis=intent["basis"],
                track=intent["track"],
                efficient=intent["efficient"],
            )
        )
        if intent["basis"] == "gpu_hours":
            check(
                all(
                    m["hours"]["relative_to_lower"] <= upstream["hour_tolerance"] + 1e-12
                    for m in matches.values()
                ),
                "unmatched trainer hours",
            )
    return models


def derive(
    intent,
    *,
    registered,
    upstream,
    handoff,
    training,
    expected_training,
    templates,
    expected_templates,
):
    """Return private model descriptors and the independent pin. No benchmark packet input."""
    api = long
    if intent["protocol"] != long.VERSION:
        from short_review import preflight as api
    seeds, _ = api.verify_intent(intent, registered=registered, upstream=upstream, handoff=handoff)
    _keys(training, ("upstream", "records", "histories"))
    check(
        training["upstream"] == intent["upstream"]
        and digest(training) == expected_training
        and digest(templates) == expected_templates,
        "changed approved training review or templates",
    )
    owners = {}
    references = (
        (intent["reference"]["snapshot"],) if api is long else intent["references"].values()
    )
    for ref in references:
        _claim(owners, ref["checkpoint"], ("qwen", ref["model"]))
    _training(training, upstream, seeds, owners)
    models = _models(
        intent, upstream, seeds, training["records"][intent["basis"]], templates, owners
    )
    return dict(
        training_review=expected_training,
        models=models,
        checkpoints=api.checkpoint_pin(intent, expected_training, models),
    )
