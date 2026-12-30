"""Synthetic generation margins and hypothetical joint losses on public parent summaries."""

from copy import deepcopy
import json
from pathlib import Path
import unittest

from route_switch import reconcile as r


def _stat(x):
    return dict(estimate=x, ci95=[x, x])


def _uniform(docs, queries, lexical, *, net=False):
    """Every fictional lookup accepts, all protected answers are correct."""
    hit = int(not net)
    values = dict(lexical_neural=lexical, always=hit, lookup=hit, joint=hit)
    counts = dict(queries=queries)
    metric = dict(cells={k: _stat(x) for k, x in values.items()}, contrasts={})
    row = dict(documents=docs, queries=queries, counts=counts)
    if not net:
        row["answer_tokens"] = 4 * queries
        counts.update(
            answer_tokens=4 * queries,
            eligible=queries,
            seen_eligible=queries,
            accepted=queries,
            declined=0,
            distinct_accepted=1,
            acceptance_rate=1.0,
            accepted_correct_address=queries,
            accepted_wrong_address=0,
            accepted_address_accuracy=1.0,
        )
    for name, x in values.items():
        counts[name + ("_net_exact" if net else "_exact")] = x * queries
        if not net:
            counts[name + "_first"] = x * queries
    for key, (b, a) in r.PAIRS.items():
        diff = values[b] - values[a]
        metric["contrasts"][key] = _stat(diff)
        for field, test in (("wins", diff > 0), ("losses", diff < 0), ("ties", not diff)):
            counts[key + "_" + field] = int(test) * queries
        counts[key + "_win_rate"] = float(diff > 0)
        counts[key + "_loss_rate"] = float(diff < 0)
        if net:
            counts[key + "_double_wins"] = counts[key + "_double_losses"] = 0
    fields = ("net_exact",) if net else ("exact", "first", "causal_nll")
    row["metrics"] = {field: deepcopy(metric) for field in fields}
    return row


def _reference(t, shared):
    if "metrics" not in t:
        return {k: _reference(v, shared) for k, v in t.items()}
    out = dict(documents=t["documents"], queries=t["queries"], metrics={})
    for field, metric in t["metrics"].items():
        a, b = metric["cells"]["lexical_neural"], metric["cells"]["always"]
        c = metric["contrasts"]
        if shared:
            cells = dict(lexical_neural=a, protected_copy=b, protected_neural=b)
            diff = {r.PARENT: c["always_minus_lexical_neural"]}
        else:
            cells = dict(neural=b, always=b, lookup=b)
            diff = dict(lookup_minus_always=c["lookup_minus_always"])
        out["metrics"][field] = dict(cells=cells, contrasts=diff)
    return deepcopy(out)


def _previous(n):
    return dict(
        queries=n,
        lookup=n,
        lookup_correct_address=n,
        lookup_wrong_address=0,
        always_exact=n,
        lookup_exact=n,
        lookup_minus_always_wins=0,
        lookup_minus_always_losses=0,
    )


def _make(linked_baseline=0, original_baseline=0):
    def link(d, n):
        return _uniform(d, n, linked_baseline)

    def view(k, n):
        return _uniform(n, n, original_baseline if k == "original" else 0)

    links = dict(
        overall=link(32, 512),
        first_query=link(32, 32),
        tasks={k: link(8, 128) for k in r.TASKS},
        domains={d: link(16, 256) for d in r.LANGUAGES},
    )
    single = {k: view(k, 40) for k in r.VIEWS}
    single["net"] = _uniform(40, 40, original_baseline, net=True)
    single["net_by_language"] = {
        d: _uniform(20, 20, original_baseline, net=True) for d in r.LANGUAGES
    }
    strata = dict(
        linked={d: {k: link(4, 64) for k in r.TASKS} for d in r.LANGUAGES},
        single={d: {k: view(k, 20) for k in r.VIEWS} for d in r.LANGUAGES},
    )
    total = deepcopy(single["original"]["counts"])
    for key in total:
        if key not in ("distinct_accepted", "accepted_address_accuracy") and not key.endswith(
            "_rate"
        ):
            total[key] = sum(single[v]["counts"][key] for v in r.VIEWS)
    for name in r.PAIRS:
        total[name + "_win_rate"] = total[name + "_wins"] / 240
        total[name + "_loss_rate"] = total[name + "_losses"] / 240
    wins = 512 * (1 - linked_baseline)
    raw = dict(
        linked=links,
        single=single,
        strata=strata,
        totals=dict(
            linked=dict(documents=32, **links["overall"]["counts"]),
            single=dict(documents=40, **total),
        ),
        reproduction=dict(
            documents=32,
            queries=512,
            seed=20261229,
            draws=10000,
            accepted=512,
            wins=wins,
            losses=0,
            **_stat(wins / 512),
        ),
    )
    tree = dict(linked=links, single=single)
    old = _reference(tree, False)
    old.update(
        tasks={k: _previous(128) for k in r.TASKS},
        conditions={k: _previous(40) for k in r.VIEWS},
        totals=dict(linked=_previous(512), single=_previous(240)),
        coverage={
            k: dict(
                queries=n, eligible=n, seen_eligible=n, lookup=dict(accepted=n, seen=n, distinct=1)
            )
            for k, n in (("linked", 512), ("single", 240))
        },
    )
    return raw, _reference(tree, True), old


def _hypothesis(delta):
    """Build a hypothetical joint arm. Existing shared and lookup results stay fixed."""
    root = Path(__file__).resolve().parents[4]

    def read(relative):
        return json.loads((root / relative).read_text())["results"]

    shared = read("results/icml2027/screens/shared-text.json")
    old = read("experiments/icml2027/signature_dev/text.json")
    prior = old["effects"]["lookup"]

    def metric(s, effects, change):
        def value(label):
            t = effects[label]["lower"]
            return dict(estimate=t["mean"], ci95=t["interval95"])

        def shift(t, sign=1):
            return dict(
                estimate=change + sign * t["estimate"],
                ci95=sorted(change + sign * x for x in t["ci95"]),
            )

        lexical = s["cells"]["lexical_neural"]
        baseline = s["contrasts"][r.PARENT]
        cells = dict(
            lexical_neural=lexical,
            always=s["cells"]["protected_copy"],
            lookup=value("full_nll"),
            joint=shift(lexical),
        )
        pair = value("minus_lexical")
        contrasts = dict(
            always_minus_lexical_neural=baseline,
            lookup_minus_lexical_neural=pair,
            lookup_minus_always=value("minus_always"),
            joint_minus_lexical_neural=dict(estimate=change, ci95=[0, 3 * change]),
            joint_minus_lookup=shift(pair, -1),
            joint_minus_always=shift(baseline, -1),
        )
        return dict(cells=cells, contrasts=contrasts)

    def counts(docs, accepted):
        return dict(
            documents=docs,
            tokens=docs * 256,
            blocks=docs * 8,
            accepted_blocks=accepted,
            declined_blocks=docs * 8 - accepted,
            protected_positions=32 * accepted,
            copy_slots=4 * accepted,
            affected_documents=accepted,
            mixed_documents=accepted,
        )

    result = {}
    for n in r.LENGTHS:
        source = prior["lengths"][n]
        k = source["active_blocks"]
        effects = source["effects"]
        record = {name: z["overall"] for name, z in effects.items()}
        full = metric(shared[n]["full"], record, delta * k)
        domains = {}
        for d in r.DOMAINS:
            record = {name: z["domains"][d] for name, z in effects.items()}
            active = int(record["minus_protected"]["lower"]["mean"] != 0)
            domains[d] = dict(
                **counts(64, active), **metric(shared[n]["domains"][d], record, 4 * delta * active)
            )
        result[n] = dict(**counts(256, k), full=full, domains=domains)
    key = "short_minus_full"
    result[key] = metric(shared[key], prior[key], delta)
    return deepcopy(result), shared, old


class Reconciliation(unittest.TestCase):
    def test_joint_gates_are_conjunctive(self):
        self.assertTrue(r.generation(*_make()))
        self.assertFalse(r.generation(*_make(linked_baseline=1)))
        self.assertFalse(r.generation(*_make(original_baseline=1)))

    def test_generation_corruption(self):
        for mutate in (
            lambda x, s, t: x["reproduction"].update(wins=1),
            lambda x, s, t: x["linked"]["overall"]["counts"].update(accepted=511),
            lambda x, s, t: x["strata"]["single"]["chinese"]["latest"].update(answer_tokens=60),
            lambda x, s, t: x["single"]["original"]["counts"].update(joint_minus_lookup_wins=True),
            lambda x, s, t: x["linked"]["tasks"].pop("math"),
            lambda x, s, t: s["linked"]["overall"]["metrics"]["first"]["cells"][
                "lexical_neural"
            ].update(ci95=[0, 1]),
            lambda x, s, t: t["conditions"]["latest"].update(lookup=0),
        ):
            args = _make()
            mutate(*args)
            with self.assertRaises(ValueError):
                r.generation(*args)

    def test_threshold_uses_mean_and_both_lengths(self):
        self.assertTrue(r.text(*_hypothesis(0.001)))
        self.assertFalse(r.text(*_hypothesis(0.001001)))

    def test_text_corruption(self):
        for mutate in (
            lambda x, s, t: x["16384"].update(tokens=8192),
            lambda x, s, t: x["4096"].update(mixed_documents=0),
            lambda x, s, t: x["4096"]["domains"]["chinese"].update(copy_slots=4),
            lambda x, s, t: x["short_minus_full"]["contrasts"][r.PRIMARY].update(ci95=[0, 0]),
            lambda x, s, t: x["4096"]["full"]["contrasts"]["joint_minus_lookup"].update(
                estimate=float("nan")
            ),
            lambda x, s, t: t["coverage"]["4096"]["lookup"].update(accepted=0),
            lambda x, s, t: s["16384"]["full"]["cells"]["lexical_neural"].update(estimate=0),
        ):
            args = _hypothesis(0.001)
            mutate(*args)
            with self.assertRaises(ValueError):
                r.text(*args)
