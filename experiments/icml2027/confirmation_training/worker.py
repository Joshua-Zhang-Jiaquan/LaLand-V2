"""One explicitly permitted segment of one registered training arm."""

from contextlib import nullcontext
from dataclasses import asdict
from finalist_dev.records import _json
import shutil

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from data import Bundle, bundle_path, check, read, save, sha
from confirmation_schedule.runtime import OrderedBundle
from long_training import contract as c, evidence as ev, policy
from long_training.worker import primary, decisions
from staged_training import contract as ct, evidence as proof, worker as sw
from training import config, execution, qualification, store, train
from training.targets import Targets, load_teacher

from . import admission, gates, runtime


def restore(home, run, step, expected, model, opt):
    """Verify the entire model shape, both moments and every counter before assignment."""
    meta = ct.cursor(home, step, expected)
    run.check_meta(meta)
    ct.frontier(meta, run.releases, step)
    data = torch.load(
        home / f"step-{step:06d}.pt", map_location="cpu", weights_only=True, mmap=True
    )
    check(data["meta"] == meta, "wrong checkpoint sidecar")
    c.optimizer_boundaries(data, model, opt, run.recipe, step, c.TOKENS[step])
    opt.zero_grad(set_to_none=True)
    opt.state.clear()
    model.load_state_dict(data["model"], strict=True)
    opt.load_state_dict(data["optimizer"])
    with torch.no_grad():
        values = list(model.state_dict().values()) + [
            item[key] for item in opt.state.values() for key in ("exp_avg", "exp_avg_sq")
        ]
        norms = torch.stack(
            [torch.linalg.vector_norm(v.float()) for v in values if v.is_floating_point()]
        )
        check(bool(torch.isfinite(norms).all()), "nonfinite checkpoint")
    return meta


class Worker(sw.Worker):
    """Share the staged record writer, developer scoring and ordered execution loop."""

    def __init__(self, run, paths, grant, pin, root, teacher, device, charge):
        self.run, self.paths, self.grant, self.pin = run, paths, grant, pin
        self.recipe, self.plan = run.recipe, grant["plan"]
        self.s = gates.Stage(grant["width"])
        self.until, self.approval = grant["until"], grant["qualification_sha256"]
        self.root, self.out, self.charge = root, paths.home(self.s.index), charge
        self.rank, self.device = dist.get_rank(), device
        self.chain = None
        check(
            dist.get_world_size() == c.WORLD and 0 <= self.rank < c.WORLD, "eight ranks required"
        )
        check(train.consensus(c.digest(grant)) == pin, "rank approval disagreement")
        primary(self.admit)

        def initialize():
            self.verified = config.releases(root)
            check(
                self.verified == run.releases and config.archive_digest() == run.release,
                "wrong release or inventory",
            )
            if self.s.index >= 2:
                schedule = policy.Schedule(**self.plan["execution"], chunk=0)
            else:
                schedule = policy.schedule(
                    self.recipe, self.plan["policy"] if self.s.index else {"mode": "stream"}
                )
            self.model = runtime.student(self.recipe, run.schedule, schedule, device)
            self.teacher = load_teacher(teacher, self.recipe, self.model, device)
            self.extra = Targets(self.model.cfg, self.teacher, root)
            self.opt = train.optimizer(self.model, device.type == "cuda")
            self.forward_update = runtime.Update(run.schedule, self.rank)
            base = dict(
                config=asdict(self.model.cfg),
                recipe=self.recipe.fixed(),
                seed=self.recipe.seed,
                world=c.WORLD,
                source=config.identity(self.recipe.model),
                release_sha256=run.release,
                inventory=config.INVENTORY,
                screen=self.verified["screen"],
                long_dev=config.LONG_DEV,
                annotations=config.LINKS if self.extra.labels else None,
                confirmation=run.binding,
                order=run.binding["schedule"]["order"],
            )
            run.check_meta(base)
            check(
                sum(p.numel() for p in self.model.parameters()) == run.model["parameters"],
                "wrong parameter count",
            )
            return base

        self.base = train.consensus(sw.local_check(initialize))
        self.net = DDP(
            self.model,
            device_ids=[self.rank] if device.type == "cuda" else None,
            bucket_cap_mb=64,
            gradient_as_bucket_view=True,
            broadcast_buffers=False,
        )
        self.state = sw.local_check(self.start)
        primary(self.ready)

    def admit(self):
        grant, out = self.grant, self.out
        self.chain = admission.verify(self.paths, self.run, grant, self.pin)
        step = grant["start"] - 1
        if step:
            prior = self.paths.home(config.STEPS[step - 1][0])
            with (prior / "cost.jsonl").open("rb") as fp:
                # The prefix was independently checked by admission.timeline.
                previous = max(_json(line)["hours"] for line in fp)
            self.charge.previous = max(previous, self.charge.previous)
            if prior != out:
                temp = out / ".import.part"
                shutil.copyfile(prior / "training.jsonl", temp)
                check(sha(temp) == grant["prefix"]["training"], "changed inherited timeline")
                temp.replace(out / "training.jsonl")
        ct.publish_once(out / f"grant-{step+1:06d}.json", grant)
        if self.s.index:
            name = "continuation.json" if self.s.index == 1 else f"plan-{self.s.width}.json"
            ct.publish_once(out / name, self.plan)
        self.charge.record(step, "admitted")
        self.charge.admitted = True

    def start(self):
        first = self.grant["start"]
        step = first - 1
        if step:
            home = self.paths.home(config.STEPS[step - 1][0])
            state = restore(
                home, self.run, step, self.grant["checkpoint_sha256"], self.model, self.opt
            )
            check(not state.get("blocked"), "prior gate closed")
            if step == c.LAST:
                check(state.pop("pending") == "separate 131072 check", "missing preflight")
            else:
                check(not state.get("pending"), "unresolved development check")
        else:
            state = dict(
                **self.base,
                step=0,
                tokens=0,
                hours=0.0,
                pins=sorted(self.recipe.pin_steps),
                cost_steps={},
                best={},
                data={},
                replays={},
                grants={},
            )
        check(
            c.digest(state["grants"]) == self.grant["prior_grants_sha256"], "lost approval chain"
        )
        state["grants"][str(first)] = self.pin
        if self.s.index == 1:
            state["long_execution"] = self.plan
            if self.approval:
                state["qualification_sha256"] = self.approval
        if self.s.index >= 2:
            origin = self.plan["origin"]
            check(
                state["qualification_sha256"] == origin["qualification_sha256"]
                and c.digest(state["long_execution"]) == origin["long_plan_sha256"],
                "65K lineage changed",
            )
            state.update(
                preflight_sha256=origin["preflight_sha256"],
                stage_plans={**self.plan["prior_plans"], str(self.s.index): c.digest(self.plan)},
                stage_approvals={
                    **self.plan["prior_approvals"],
                    **({str(self.s.index): self.approval} if self.approval else {}),
                },
            )
        return state

    def ready(self):
        check(self.charge.previous >= self.state["hours"], "billing moved backwards")
        if self.state["step"] >= self.s.replay:
            if self.s.index >= 2:
                proof.replay_files(self.out, self.state, self.plan)
            else:
                ev.read_replay(self.out, self.state, self.s.index)
        save(
            self.out / "run.json",
            dict(
                **self.base,
                requested=self.s.last,
                grant_sha256=self.pin,
                params=self.run.model["parameters"],
                trainable=sum(p.numel() for p in self.model.parameters() if p.requires_grad),
                teacher_params=(
                    sum(p.numel() for p in self.teacher.parameters()) if self.teacher else 0
                ),
                **({"long_execution": self.state["long_execution"]} if self.s.index else {}),
            ),
        )
        store.mark(self.out, "running")

    def load(self, cursor):
        step = cursor["step"]
        check(
            cursor["file"] == f"step-{step:06d}.pt" and step == self.state["step"],
            "wrong replay anchor",
        )
        meta = sw.local_check(
            lambda: restore(self.out, self.run, step, cursor["sha256"], self.model, self.opt)
        )
        check(
            meta["grants"] == self.state["grants"]
            or (
                step == self.grant["start"] - 1
                and c.digest(meta["grants"]) == self.grant["prior_grants_sha256"]
            ),
            "changed permit at replay",
        )
        return meta

    def bundle(self, start, n, b, count):
        path = bundle_path(self.root, start)
        check(sha(path / "release.json") == self.verified[path.name], "wrong release at load")
        data = OrderedBundle(self.run.schedule, start, Bundle(path))
        check(
            (data.part.width, data.part.batch, data.part.count) == (n, b, count),
            "wrong release shape",
        )
        self.state["data"][path.name] = self.verified[path.name]
        return data

    def advance(self, step, data, begin, trace=None):
        _, n, b = config.STEPS[step - 1]
        for group in self.opt.param_groups:
            group["lr"] = self.recipe.lr(step, c.TOKENS[step])
        with policy.trace_factory(self.recipe) if trace is not None else nullcontext():
            metrics = self.forward_update(
                self.net,
                self.opt,
                data,
                begin,
                n,
                b,
                step,
                self.device,
                self.recipe,
                self.extra,
                trace,
            )
        check(0 < metrics["peak_board_fraction"] < ev.LIMIT, "training memory envelope")
        return metrics

    def replay(self, step, data, begin):
        trace = execution.Trace(self.device)
        observed = self.advance(step, data, begin, trace)

        def sample():
            return qualification.sample(self.net, self.opt), ev.gradients(self.net)

        work, before = sw.local_check(
            lambda: (trace.finish(self.net, self.opt, self.teacher), sample())
        )
        anchor = primary(lambda: read(self.out / "latest.json"))
        check(anchor["step"] == self.s.first, "missing first stage checkpoint")
        self.load(anchor)
        metrics = self.advance(step, data, begin)
        check(metrics["input_sha256"] == observed["input_sha256"], "wrong replayed samples")
        stats = sw.local_check(lambda: ev.compare(observed, metrics, before, sample()))
        checks, parts = train.gather(stats), train.gather(work)

        def publish():
            report = execution.combine(parts, step, observed, metrics)
            log = self.out / f"execution-{self.s.width}.json"
            save(log, report)
            record = dict(
                step=step,
                checks=checks,
                execution_sha256=sha(log),
                plan_sha256=c.digest(self.plan),
                input_sha256=metrics["input_sha256"],
                order=self.base["order"],
                grant_sha256=self.pin,
            )
            cfg = self.base["config"]
            if self.s.index >= 2:
                proof.replay_check(record, report, cfg, self.plan)
            else:
                ev.verify_replay(record, report, cfg, self.s.index, self.plan)
            save(self.out / f"replay-{self.s.width}.json", record)
            self.charge.record(step, "replayed")
            return record

        self.state["replays"][str(self.s.index)] = primary(publish)
        return metrics

    def development(self, step, metrics, retrieve):
        if step == self.s.last and self.s.index < 2:
            from types import SimpleNamespace

            def references():
                refs = (
                    [read(self.out / "dev-128.json")]
                    if not self.s.index
                    else ev.references(self.paths.parent16, self.recipe)
                )
                self.chain = SimpleNamespace(reports=refs)

            primary(references)
        report = super().development(step, metrics, retrieve)
        if step == c.LAST:
            passed = report["promotion"]
            report.update(gate_65536=passed, requires_131072=passed, promotion=False)
            if passed:
                self.state["pending"] = "separate 131072 check"
        return report

    def update(self, step, data, begin):
        state = self.state
        stage, n, b = config.STEPS[step - 1]
        check(
            stage == self.s.index
            and step == state["step"] + 1
            and state["tokens"] + n * b == c.TOKENS[step] <= 10**10,
            "skipped or excessive exposure",
        )
        advance = self.replay if step == self.s.replay else self.advance
        metrics = advance(step, data, begin)
        state.update(step=step, tokens=c.TOKENS[step], input_sha256=metrics["input_sha256"])
        control = torch.tensor(
            [float(sw.stopping(self.out)), self.charge.hours() if not self.rank else 0.0],
            device=self.device,
            dtype=torch.float64,
        )
        dist.all_reduce(control, op=dist.ReduceOp.MAX)
        pause, hours = control.tolist()
        due, score, retrieve = decisions(
            step, self.until, state, hours, self.recipe.pin_hours, bool(pause)
        )
        report = self.development(step, metrics, retrieve) if score and step > 2 else None
        if report is not None and not pause:
            pause = any(train.gather(sw.stopping(self.out)))
        if step in self.s.pins or pause:
            state["pins"] = sorted(set((*state["pins"], step)))
            due = True
        saved = primary(lambda: self.record(step, metrics, report, due))
        if step in self.s.pins or pause:
            self.state = self.load(saved)
            primary(lambda: sw.restored(self.out, self.charge, saved))
        return bool(pause)

    def finish(self):
        if self.until == self.s.profile:
            gates.profile(self.paths, self.run, self.s, self.plan, publish=True)
            return "paused at checkpoint" if not self.s.index else "awaiting profile review"
        value = gates.boundary(self.paths, self.run, self.s, self.plan, self.approval, self.chain)
        ct.publish_once(self.out / f"boundary-{self.s.width}.json", value)
        if not value["passed"]:
            return "held at development gate"
        return (
            "complete",
            "awaiting separate 131K review",
            "awaiting next stage clearance",
            "awaiting next stage clearance",
            "10B complete, awaiting review",
        )[self.s.index]
