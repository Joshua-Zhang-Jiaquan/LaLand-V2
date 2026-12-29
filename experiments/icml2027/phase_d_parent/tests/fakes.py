"""Fabricated release commitments, scores and clocks. No text or held-out material."""

from hashlib import sha256
from pathlib import Path

from data import PANEL, bundles, bundle_path
from analysis_dev import screens
from campaign import matrix
from confirmation import contract, selection, stages
from evaluation import decision
from evaluation.long_context import digest
from finalist_dev import bridge, clocks, development, profiler, reports
from training import audit, config
from long_training import contract as c
from phase_d_parent import roster


def packet(monkeypatch):
    releases = {bundle_path(Path("."), start).name: digest(start) for start, *_ in bundles()}
    releases["screen"] = reports.SCREEN_RELEASE
    inventory = sha256("".join(releases.values()).encode()).hexdigest()
    for mod in (reports, config, stages, c, audit):
        monkeypatch.setattr(mod, "INVENTORY", inventory)
    order = reports.order_id(releases)
    names = list(matrix.DESIGN)
    objective = dict(
        split="development",
        endpoint=512,
        positions=268435456,
        objective=screens.SUBJECT,
        checkpoints={name: digest(name) for name in names},
        eligible_order=[screens.SUBJECT],
    )
    objective["arms"] = {
        name: dict(
            short_relative=dict.fromkeys(
                decision.DOMAINS, 0.0 if name == screens.SUBJECT else 0.5
            ),
            eligible=name == screens.SUBJECT,
            net_count=1,
            linked_first_nll=2.0,
            block_start_nll=2.0,
        )
        for name in names
    }
    anchor = dict(
        anchor="17-lexical",
        diagnostic_only=False,
        rows={
            name: dict(
                eligible=name == "17-lexical",
                net_count=2,
                linked_causal=2.0,
                causal=2.0,
                positions_per_second=1.0,
            )
            for name in matrix.ANCHORS
        },
    )
    monkeypatch.setattr(roster, "OBJECTIVES", digest(objective))
    monkeypatch.setattr(roster, "ANCHOR", digest(anchor))
    all_rows = {}
    for key in names:
        all_rows[f"obj-{key}-s42"] = dict(
            variant=digest(["legacy", key]),
            release=digest("legacy"),
            status="complete",
            seed=42,
            step=512,
            positions=268435456,
            checkpoint=digest(key),
        )
    picked = ["23-latent", "21-local", "34-dense", "17-lexical"]
    catalog = matrix.catalog(anchor["anchor"])
    for label, a in catalog.items():
        spec = matrix.experiment(label, a, screens.SUBJECT)
        ident = spec["id"]
        cfg = config.Recipe(**spec["config"])
        row = dict(
            status="held",
            id=ident,
            variant=reports.variant(cfg.fixed()),
            seed=42,
            release=screens.screen_origin(label, a)[1],
        )
        if label in picked:
            row.update(
                status="complete",
                step=512,
                positions=268435456,
                checkpoint=digest([label, 512]),
                inventory=inventory,
                order=order,
                source=screens.TRAINERS[cfg.model],
                qualified=True,
                teacher=cfg.teacher_sha256,
                teacher_hours=1.25 if cfg.teacher_sha256 else 0.0,
                rounds=a.get("rounds", 1),
            )
        all_rows[ident] = row
    manifest = dict(
        policy=digest(profiler.policy()),
        source=profiler.source_id(),
        cells=[digest(["serving", i]) for i in range(5)],
    )
    shortlist = dict(
        protocol=selection.VERSION,
        extension=bridge.VERSION,
        analysis=bridge.analysis_id(),
        seed=42,
        screens=all_rows,
        finalists=sorted(f"s{n}-s42" for n in picked),
        tolerance=0.02,
        target_hours=10.0,
        order=order,
        inventory=inventory,
        panel=PANEL,
        serving_workload=profiler.validate(manifest),
        manifest=manifest,
        clock=clocks.VERSION,
        observer=development.source_id(),
    )
    results = {}
    for i, label in enumerate(picked):
        name = f"s{label}-s42"
        row = all_rows[name]
        metrics = dict(
            split="development",
            oracle=False,
            panel=PANEL,
            serving_workload=shortlist["serving_workload"],
            teacher_hours=row["teacher_hours"],
            nll=dict.fromkeys(decision.DOMAINS, 2.0 + i * 0.1),
            net=dict.fromkeys(decision.LANGUAGES, 2),
            seconds_per_token=0.01,
        )
        results[name] = dict(
            seed=42,
            release=row["release"],
            variant=row["variant"],
            from_checkpoint=row["checkpoint"],
            inventory=inventory,
            order=order,
            status="complete",
            positions=dict(
                metrics,
                step=2048,
                positions=2048 * 524288,
                hours=12.0,
                checkpoint=digest([label, 2048]),
            ),
            gpu_hours=dict(
                metrics,
                step=1800,
                positions=1800 * 524288,
                hours=10.0 - row["teacher_hours"],
                checkpoint=digest([label, 1800]),
            ),
        )
    nominees = dict(shortlist=shortlist, results=results)
    ranking = selection.score(nominees, expected_sha256=digest(shortlist))
    pair = dict(candidate=picked[0], control=picked[2])
    models = {
        role: roster.model_spec(matrix.experiment(label, catalog[label], screens.SUBJECT))[0]
        for role, label in pair.items()
    }
    runs = {
        str(seed): dict(
            order=roster.order_id(seed), **{k: f"c{label}-s{seed}" for k, label in pair.items()}
        )
        for seed in roster.SEEDS
    }
    intent = dict(
        protocol="paired-v1",
        extension=contract.VERSION,
        stage="confirmation",
        scale="200m",
        analysis=contract.analysis_id(),
        schedule=stages.schedule_id(),
        tokenizer=stages.TOKENIZER,
        inventory=inventory,
        **ranking["selected"],
        audit=digest("synthetic-audit"),
        selection=digest(ranking),
        shortlist=digest(shortlist),
        clock="trainer_h100_hours",
        trainer_hours=100.0,
        hour_tolerance=0.02,
        bands=[0.0, 0.5, 1.0],
        runs=runs,
        models=models,
        serving=dict(
            basis="gpu_hours",
            efficient=ranking["selected"]["control"],
            grids={s: digest(["grid", s]) for s in runs},
        ),
        secondary=[],
        endpoints=[],
        secondary_method="whole-seed-sign-flip-v1",
        alpha=0.05,
    )
    root = Path(roster.__file__).resolve().parents[1]
    manifest = "".join(
        f"{v}  {(root/k).resolve().relative_to(root.parents[1])}\n"
        for k, v in roster.dependencies(root).items()
    )
    return dict(
        protocol=roster.VERSION,
        intent=intent,
        nominees=nominees,
        objectives=objective,
        anchor=anchor,
        releases=releases,
        operations=dict(
            commit=digest("parent-commit"),
            release_sha256=sha256(manifest.encode()).hexdigest(),
            manifest=manifest,
            minutes=dict(candidate=300, control=300),
            later_gpu_hours=1600.0,
        ),
    )


def pins(packet):
    return dict(registered=contract.intent_id(packet["intent"]), expected=digest(packet))
