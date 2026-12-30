"""Real BF16 tensors on a small serial training fixture, no model checkpoint or corpus."""

from collections import Counter
from dataclasses import asdict, replace

from confirmation_training.binding import bind
from data import check
from row_replay import study
from row_replay import worker as reference
from stream_cast import candidate

from .policy import Policy, SCHEDULES


class Student(study.Student, Policy, candidate.Research):
    """The instrumented forward delegates to Policy and the existing row cast lease."""


def setup(decoder):
    cfg, recipe, view = study.setup(decoder)
    cfg = replace(cfg, copy_dim=64)
    check(cfg.adjusted and cfg.hierarchy == (decoder == "diffusion"), "different model")
    recipe.architecture = asdict(cfg)
    return cfg, recipe, view


def one(schedule, decoder, group):
    check(schedule in SCHEDULES and type(group) is int and group in (2, 4), "unknown configuration")
    aggregate = Counter()

    def init(cfg, reduced):
        check(not reduced and cfg.copy_dim == 64, "unexpected policy")
        if schedule == "native":
            return study.Student(cfg, False)
        net = Student(cfg, False)
        net.schedule = schedule
        return net

    def serial(model, group, recipe, bundle, batch, indices, bf16, log):
        check(len(indices) == 1 and bf16, "unregistered rank")
        args = model, group, recipe, bundle, batch, indices, bf16, log
        if schedule == "native":
            check(type(model) is study.Student, "changed reference")
            return study._group(*args)
        check(model.schedule == schedule and model._lease is None, "changed schedule")
        with model.one_row() as count:
            out = study._group(*args)
        check(
            model._lease is None
            and count.backward == count.casts == 1
            and count.forward > 0
            and count.replay > 0,
            "cast lifetime",
        )
        aggregate.update(asdict(count))
        return out

    run = bind(study.run, setup=setup, Student=init, _group=serial)
    result = run("serial_nested", decoder, True, group)
    if schedule != "native":
        check(
            aggregate["forward"] == result.work["forward"]["ce_entries"]
            and aggregate["replay"] == result.work["backward"]["ce_entries"]
            and aggregate["projections"] == sum(v["ce_positions"] for v in result.work.values())
            and aggregate["backward"] == aggregate["casts"] == 16,
            "unaccounted CE visit",
        )
    return result, dict(aggregate)


def sample(decoder, group):
    ref, empty = one("native", decoder, group)
    check(not empty, "unexpected cast")
    cells = {}
    for schedule in SCHEDULES:
        trial, leases = one(schedule, decoder, group)
        obs = reference.compare(ref, trial)
        if schedule == "native":
            check(
                obs["identical"] and trial.work == ref.work and not leases, "failed native repeat"
            )
        cells[schedule] = dict(obs, leases=leases)
    return dict(
        decoder=decoder,
        group=group,
        precision="bf16",
        copy_dim=64,
        initial=ref.initial,
        inputs_sha256=reference.digest(reference.encode(ref.inputs)),
        reference_pages=reference.fingerprint({"pairs": ref.route}),
        cells=cells,
    )
